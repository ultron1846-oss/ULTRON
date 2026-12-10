"""Hybrid verified-distillation, dual-GPU looped-Muon scaling & 3-tier cascade.

Combines the best of pretrained frontier-small open weights AND 100% from-scratch
ULTRON neural weights under strict SymPy/AST provenance separation:

1. **Stage 1 — Verifier-Filtered Trace Harvest (and optional Teacher QLoRA):**
   Collects deterministic Math-16 traces plus external open problems (GSM8K,
   NuminaMath, OpenMathInstruct, Hendrycks MATH, or custom JSONL). When an
   optional teacher backend (e.g. ``Qwen2.5-Math-1.5B`` / ``Qwen3-1.7B``) is
   supplied, runs best-of-N rejection sampling, executes emitted ``expr:`` lines
   strictly through ULTRON's AST-allowlisted :func:`evaluate_tir_expr`, and
   keeps **only** safe solutions matching the verified ground truth.
2. **Stage 2 — Scaled Looped-Muon Student From-Scratch Training:**
   Trains compact-to-62M looped Qwen3/GQA ``UltronLM`` models (``student-3m``,
   ``student-15m``, ``student-33m`` [61.3M effective], ``student-62m`` [61.4M
   unique / 116.4M effective]) with ``Muon`` + ``AdamW``, AMP (``fp16``/``bf16``),
   gradient accumulation, dual-GPU ``torchrun`` DDP (e.g. Kaggle ``GPU T4 x2``),
   per-row ``int8`` ``.safetensors`` export (~4.2–4.3 bits/eff-param), and exact
   SHA-256-verified auto-resume synced to Google Drive / private Hugging Face Hub.
3. **Stage 3 — Three-Tier Hybrid Inference Cascade (:class:`HybridMathCascade`):**
   Tier 1: Deterministic exact SymPy/Python engine (``verified=True``).
   Tier 2: Fast native ULTRON ``int8`` student TIR (``verified=False``; fails
   closed on invalid/unsafe syntax and escalates).
   Tier 3: Pretrained / LoRA-tuned teacher with best-of-N TIR consensus
   (``verified=False``, exact vote count reported).
"""

from __future__ import annotations

import collections as _collections
import dataclasses as _dataclasses
import decimal as _decimal
import fractions as _fractions
import hashlib as _hashlib
import json as _json
import math as _math
import os as _os
import random as _random
import re as _re
import shutil as _shutil
import time as _time
from datetime import datetime as _datetime, timezone as _timezone
from pathlib import Path as _Path
from typing import Any as _Any, Callable as _Callable, Iterable as _Iterable, Mapping as _Mapping, Sequence as _Sequence

import torch as _torch
import torch.nn.functional as _F

from .checkpoint_sync import (
    CheckpointSyncManager as _CheckpointSyncManager,
    LocalDirSyncBackend as _LocalDirSyncBackend,
    load_resumable_state as _load_resumable_state,
    local_latest_verified_step as _local_latest_verified_step,
    save_resumable_state as _save_resumable_state,
)
from .lm import LMConfig as _LMConfig, UltronLM as _UltronLM
from .math16_weights import (
    SPECIAL_TOKENS as _SPECIAL_TOKENS,
    apply_layer_sharing as _apply_layer_sharing,
    bind_number_slots as _bind_number_slots,
    build_math16_splits as _build_math16_splits,
    compute_weight_efficiency_metrics as _compute_weight_efficiency_metrics,
    evaluate_tir_expr as _evaluate_tir_expr,
    export_ultron_lm_to_hf as _export_ultron_lm_to_hf,
    format_compact_prompt as _format_compact_prompt,
    resolve_tir_slots as _resolve_tir_slots,
    train_math16_hf_tokenizer as _train_math16_hf_tokenizer,
)
from .math_word_problems import (
    STEM_TOPICS as _STEM_TOPICS,
    classify_topic as _classify_topic,
    extract_boxed_answer as _extract_boxed_answer,
    format_chat_prompt as _format_chat_prompt,
    solve_math_deterministic as _solve_math_deterministic,
)
from .muon import Muon as _Muon, split_parameters as _split_parameters
from .pretrained import (
    load_hf_tokenizer as _load_hf_tokenizer,
    load_into_ultron_lm as _load_into_ultron_lm,
    verify_checksums as _verify_checksums,
    write_checksums as _write_checksums,
)
from .training_stability import lm_z_loss as _lm_z_loss

TRACE_SCHEMA_VERSION = 1

_GSM8K_ANS_RE = _re.compile(r"####\s*([^\n]+)")
_NUMBER_TOKEN_RE = _re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_FRAC_RE = _re.compile(r"^([+-]?\d+)\s*/\s*([+-]?\d+)$")
_LATEX_FRAC_RE = _re.compile(r"^\\d?frac\{([+-]?\d+)\}\{([+-]?\d+)\}$")
_SAFE_TRACE_CHARS_RE = _re.compile(r"\s+")
_UNSAFE_EXPR_MARKERS = (
    "__import__",
    "import ",
    "eval(",
    "exec(",
    "open(",
    "os.",
    "sys.",
    "subprocess",
    "lambda ",
    "compile(",
    "getattr(",
    "setattr(",
    "builtins",
)


@_dataclasses.dataclass(frozen=True)
class ScaledStudentConfig:
    """Architecture preset for scalable looped Qwen3/GQA ``UltronLM`` students."""

    name: str
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    intermediate_size: int
    context: int
    layer_sharing: tuple[int, ...] | None = None
    qk_norm: bool = True
    rope_base: float = 10000.0
    default_steps: int = 2000
    default_batch_size: int = 16
    default_grad_accum: int = 2
    default_lr: float = 0.015
    default_optimizer: str = "muon"
    description: str = ""


SCALED_STUDENT_CONFIGS: dict[str, ScaledStudentConfig] = {
    "student-smoke": ScaledStudentConfig(
        name="student-smoke",
        vocab_size=320,
        hidden_size=64,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        intermediate_size=128,
        context=128,
        layer_sharing=None,
        default_steps=8,
        default_batch_size=4,
        default_grad_accum=1,
        default_lr=0.015,
        description="Tiny 0.09M fixture for fast CPU CI & resume-equivalence checks.",
    ),
    "student-3m": ScaledStudentConfig(
        name="student-3m",
        vocab_size=1024,
        hidden_size=256,
        num_layers=6,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=896,
        context=256,
        layer_sharing=(0, 1, 2, 0, 1, 2),
        default_steps=2000,
        default_batch_size=32,
        default_grad_accum=1,
        default_lr=0.018,
        description="2.92M unique / 5.57M eff (3x2 looped, ~2.9 MB int8) — quick single-session T4 run.",
    ),
    "student-15m": ScaledStudentConfig(
        name="student-15m",
        vocab_size=4096,
        hidden_size=512,
        num_layers=10,
        num_heads=8,
        num_kv_heads=2,
        intermediate_size=1280,
        context=512,
        layer_sharing=(0, 1, 2, 3, 4, 0, 1, 2, 3, 4),
        default_steps=5000,
        default_batch_size=16,
        default_grad_accum=4,
        default_lr=0.015,
        description="15.22M unique / 28.32M eff (5x2 looped, ~15.2 MB int8) — recommended Kaggle T4x2 sweet spot.",
    ),
    "student-33m": ScaledStudentConfig(
        name="student-33m",
        vocab_size=8192,
        hidden_size=640,
        num_layers=12,
        num_heads=10,
        num_kv_heads=2,
        intermediate_size=1920,
        context=512,
        layer_sharing=(0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5),
        default_steps=10000,
        default_batch_size=8,
        default_grad_accum=8,
        default_lr=0.012,
        description="33.28M unique / 61.29M eff (6x2 looped, ~33.3 MB int8) — >60M effective virtual depth at half storage.",
    ),
    "student-62m": ScaledStudentConfig(
        name="student-62m",
        vocab_size=8192,
        hidden_size=768,
        num_layers=16,
        num_heads=12,
        num_kv_heads=4,
        intermediate_size=2304,
        context=1024,
        layer_sharing=(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7),
        default_steps=20000,
        default_batch_size=4,
        default_grad_accum=16,
        default_lr=0.010,
        description="61.37M unique / 116.42M eff (8x2 looped, ~61.4 MB int8) — clears 60M unique floor with 116M virtual capacity.",
    ),
}


@_dataclasses.dataclass(frozen=True)
class CascadeResult:
    """Transparent result of :class:`HybridMathCascade` with strict provenance tags."""

    solved: bool
    verified: bool
    tier: str  # "deterministic" | "student_tir" | "teacher_best_of_n" | "none"
    status: str
    domain: str
    topic: str
    answer: str | None
    expr: str | None
    model_used: str | None
    steps: tuple[str, ...]
    teacher_votes: int = 0
    teacher_samples: int = 0

    def to_dict(self) -> dict[str, _Any]:
        return _dataclasses.asdict(self)


def count_scaled_student_params(cfg: ScaledStudentConfig) -> dict[str, _Any]:
    """Compute exact unique & effective parameter counts on ``meta`` device (zero RAM)."""
    with _torch.device("meta"):
        model = _UltronLM(
            _LMConfig(
                vocab_size=cfg.vocab_size,
                hidden_size=cfg.hidden_size,
                num_layers=cfg.num_layers,
                num_heads=cfg.num_heads,
                num_kv_heads=cfg.num_kv_heads,
                intermediate_size=cfg.intermediate_size,
                context=cfg.context,
                rope_base=cfg.rope_base,
                qk_norm=cfg.qk_norm,
                tied_embeddings=True,
            )
        )
        if cfg.layer_sharing is not None:
            info = _apply_layer_sharing(model, cfg.layer_sharing)
            unique_p = int(info["unique_params"])
            eff_p = int(info["effective_params"])
        else:
            unique_p = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
            eff_p = unique_p
    return {
        "name": cfg.name,
        "unique_params": unique_p,
        "effective_params": eff_p,
        "head_dim": cfg.hidden_size // cfg.num_heads,
        "estimated_int8_mb": round(unique_p / 1e6, 2),
        "estimated_bits_per_eff_param": round(8.0 * unique_p / max(eff_p, 1), 3),
    }


def _canonical_answer_str(raw: str | None) -> str:
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    s = s.strip("$").strip()
    if s.endswith(".") and not s.endswith(".."):
        s = s[:-1].strip()
    if s.endswith("%"):
        s = s[:-1].strip()
    s = s.replace(",", "")
    s = _SAFE_TRACE_CHARS_RE.sub(" ", s).strip()
    m_latex = _LATEX_FRAC_RE.fullmatch(s)
    if m_latex:
        num, den = int(m_latex.group(1)), int(m_latex.group(2))
        if den != 0:
            frac = _fractions.Fraction(num, den)
            return str(frac.numerator) if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"
    m_frac = _FRAC_RE.fullmatch(s)
    if m_frac:
        num, den = int(m_frac.group(1)), int(m_frac.group(2))
        if den != 0:
            frac = _fractions.Fraction(num, den)
            return str(frac.numerator) if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"
    if _NUMBER_TOKEN_RE.fullmatch(s):
        try:
            dec = _decimal.Decimal(s).normalize()
            if dec == 0:
                return "0"
            if dec == dec.to_integral_value():
                return str(int(dec))
            return format(dec, "f").rstrip("0").rstrip(".")
        except (_decimal.InvalidOperation, ValueError):
            pass
    return s.lower()


def _answers_match(pred: str | None, gold: str | None, *, rel_tol: float = 1e-6) -> bool:
    cp = _canonical_answer_str(pred)
    cg = _canonical_answer_str(gold)
    if not cp or not cg:
        return False
    if cp == cg:
        return True
    try:
        fp = float(_fractions.Fraction(cp)) if "/" in cp else float(cp)
        fg = float(_fractions.Fraction(cg)) if "/" in cg else float(cg)
        if _math.isfinite(fp) and _math.isfinite(fg):
            return _math.isclose(fp, fg, rel_tol=rel_tol, abs_tol=1e-9)
    except (ValueError, ZeroDivisionError):
        pass
    return False


def _extract_expr_and_topic(raw: str, default_topic: str) -> tuple[str, str | None, str | None]:
    topic = default_topic
    expr: str | None = None
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith("topic:"):
            cand = s.split(":", 1)[1].strip().lower()
            if cand in _STEM_TOPICS:
                topic = cand
        elif low.startswith("expr:") and expr is None:
            expr = s.split(":", 1)[1].strip()
    boxed = _extract_boxed_answer(raw)
    return topic, expr, boxed


def _looks_unsafe_expr(expr: str) -> bool:
    low = expr.lower()
    return any(marker in low for marker in _UNSAFE_EXPR_MARKERS)


def verify_and_select_candidate(
    question: str,
    candidates: _Sequence[str],
    *,
    gold_answer: str | None = None,
    default_topic: str | None = None,
) -> dict[str, _Any] | None:
    """Safely evaluate candidate TIR solutions and return the best verified/consensus pick.

    * When ``gold_answer`` is provided: keeps **only** candidates whose
      AST-allowlisted :func:`evaluate_tir_expr` output equals ``gold_answer``,
      setting ``verified=True``. Returns ``None`` if none pass (fail-closed).
    * When ``gold_answer`` is ``None`` (inference best-of-N): prefers the
      highest-vote safely executed TIR answer (falling back to boxed answer
      only when no TIR candidate succeeded), always setting ``verified=False``.
    """
    cls = _classify_topic(question)
    base_topic = default_topic or cls.topic
    slot_q, slots = _bind_number_slots(question)

    evaluated: list[dict[str, _Any]] = []
    boxed_only: list[dict[str, _Any]] = []
    rejected_unsafe_or_invalid = 0

    for raw in candidates:
        if not isinstance(raw, str) or not raw.strip():
            rejected_unsafe_or_invalid += 1
            continue
        topic, raw_expr, boxed = _extract_expr_and_topic(raw, base_topic)
        if raw_expr is not None:
            if _looks_unsafe_expr(raw_expr):
                rejected_unsafe_or_invalid += 1
                continue
            resolved = _resolve_tir_slots(raw_expr, slots) if slots else raw_expr
            ans = _evaluate_tir_expr(resolved)
            if ans is None:
                rejected_unsafe_or_invalid += 1
                continue
            evaluated.append({
                "topic": topic,
                "domain": cls.domain,
                "slot_question": slot_q,
                "slots": list(slots),
                "slot_expr": raw_expr,
                "tir_expr": resolved,
                "answer": ans,
                "canon": _canonical_answer_str(ans),
                "raw": raw.strip(),
            })
        elif boxed is not None and gold_answer is None:
            boxed_only.append({
                "topic": topic,
                "domain": cls.domain,
                "slot_question": slot_q,
                "slots": list(slots),
                "slot_expr": None,
                "tir_expr": None,
                "answer": boxed,
                "canon": _canonical_answer_str(boxed),
                "raw": raw.strip(),
            })
        else:
            rejected_unsafe_or_invalid += 1

    if gold_answer is not None:
        matches = [c for c in evaluated if _answers_match(c["answer"], gold_answer)]
        if not matches:
            return None
        # Prefer shortest clean slot expression on ties
        matches.sort(key=lambda c: (len(c["slot_expr"] or ""), len(c["tir_expr"] or "")))
        best = dict(matches[0])
        best["verified"] = True
        best["votes"] = len(matches)
        best["total_candidates"] = len(candidates)
        best["rejected_unsafe_or_invalid"] = rejected_unsafe_or_invalid
        return best

    pool = evaluated if evaluated else boxed_only
    if not pool:
        return None
    counts = _collections.Counter(c["canon"] for c in pool if c["canon"])
    if not counts:
        return None
    top_canon, top_votes = counts.most_common(1)[0]
    winners = [c for c in pool if c["canon"] == top_canon]
    winners.sort(key=lambda c: len(c["slot_expr"] or c["raw"]))
    best = dict(winners[0])
    best["verified"] = False
    best["votes"] = int(top_votes)
    best["total_candidates"] = len(candidates)
    best["rejected_unsafe_or_invalid"] = rejected_unsafe_or_invalid
    return best


def normalize_external_problem_rows(
    rows: _Iterable[_Mapping[str, _Any]],
    *,
    default_source: str = "external",
) -> tuple[list[dict[str, _Any]], int]:
    """Normalize GSM8K, NuminaMath, OpenMath, or generic JSONL problem rows.

    Returns ``(accepted_rows, rejected_count)``. Any row carrying an explicit
    ``tir_expr`` is checked against ``answer`` with :func:`evaluate_tir_expr`
    and rejected if it disagrees or fails safety checks.
    """
    accepted: list[dict[str, _Any]] = []
    rejected = 0
    for row in rows:
        if not isinstance(row, _Mapping):
            rejected += 1
            continue
        question = str(row.get("question") or row.get("problem") or row.get("prompt") or "").strip()
        if not question:
            rejected += 1
            continue
        ans_raw = row.get("answer")
        solution = str(row.get("solution") or "")
        answer = ""
        if ans_raw is not None:
            s_ans = str(ans_raw).strip()
            m_gsm = _GSM8K_ANS_RE.search(s_ans)
            if m_gsm:
                answer = m_gsm.group(1).strip()
            else:
                bx = _extract_boxed_answer(s_ans)
                answer = bx if bx is not None else s_ans
        elif solution:
            bx = _extract_boxed_answer(solution)
            m_gsm = _GSM8K_ANS_RE.search(solution)
            answer = bx or (m_gsm.group(1).strip() if m_gsm else "")
        if not answer:
            rejected += 1
            continue

        tir_expr = row.get("tir_expr") or row.get("expr")
        slot_expr = row.get("slot_expr")
        if tir_expr is not None:
            tir_s = str(tir_expr).strip()
            if _looks_unsafe_expr(tir_s):
                rejected += 1
                continue
            eval_ans = _evaluate_tir_expr(tir_s)
            if eval_ans is None or not _answers_match(eval_ans, answer):
                rejected += 1
                continue
            answer = eval_ans
            tir_expr = tir_s

        cls = _classify_topic(question)
        topic = str(row.get("topic") or cls.topic).strip().lower()
        if topic not in _STEM_TOPICS:
            topic = cls.topic
        accepted.append({
            "question": question,
            "answer": str(answer).strip(),
            "topic": topic,
            "domain": str(row.get("domain") or cls.domain).strip().lower(),
            "source": str(row.get("source") or default_source).strip(),
            "tir_expr": tir_expr,
            "slot_expr": str(slot_expr).strip() if slot_expr else None,
        })
    return accepted, rejected


def _make_trace_record(
    *,
    question: str,
    topic: str,
    domain: str,
    slot_question: str,
    slots: _Sequence[str],
    slot_expr: str,
    tir_expr: str,
    answer: str,
    source: str,
    verified: bool,
    teacher_model: str | None = None,
) -> dict[str, _Any]:
    prompt_text = _format_compact_prompt(f"[slots={len(slots)}] {slot_question}")
    target_text = f"topic: {topic}\nexpr: {slot_expr}<|im_end|>"
    key_blob = f"{question}\n{slot_expr}\n{answer}".encode("utf-8")
    trace_id = _hashlib.sha256(key_blob).hexdigest()[:24]
    return {
        "schema_version": TRACE_SCHEMA_VERSION,
        "trace_id": trace_id,
        "source": source,
        "teacher_model": teacher_model,
        "verified": bool(verified),
        "domain": domain,
        "topic": topic,
        "question": question,
        "slot_question": slot_question,
        "slots": list(slots),
        "slot_expr": slot_expr,
        "tir_expr": tir_expr,
        "answer": answer,
        "prompt": prompt_text,
        "target": target_text,
    }


def harvest_verified_traces(
    out_jsonl: str | _Path,
    *,
    include_math16: bool = True,
    math16_per_family: int = 140,
    external_problems: _Iterable[_Mapping[str, _Any]] = (),
    teacher_backend: _Any | None = None,
    best_of_n: int = 4,
    teacher_max_new_tokens: int = 192,
    seed: int = 42,
) -> dict[str, _Any]:
    """Build a deduplicated JSONL corpus of AST/SymPy-verified TIR traces.

    Only candidates whose executed TIR expression exactly matches the verified
    ground-truth answer are written (``verified=True``). Also writes a sibling
    ``<stem>.manifest.json`` with SHA-256 checksum and source breakdown.
    """
    out_path = _Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    records: list[dict[str, _Any]] = []
    builtin_kept = 0
    external_direct_kept = 0
    teacher_kept = 0
    teacher_rejected = 0
    normalize_rejected = 0
    source_counts: dict[str, int] = {}

    def _add(rec: dict[str, _Any]) -> bool:
        tid = rec["trace_id"]
        if tid in seen_ids:
            return False
        seen_ids.add(tid)
        records.append(rec)
        src = rec["source"]
        source_counts[src] = source_counts.get(src, 0) + 1
        return True

    if include_math16 and math16_per_family > 0:
        splits = _build_math16_splits(
            train_per_family=math16_per_family,
            eval_numbers_per_family=2,
            eval_phrasings_per_family=2,
            seed=seed,
        )
        for ex in splits.train:
            slot_q, slots = _bind_number_slots(ex.question)
            resolved = _resolve_tir_slots(ex.slot_expr, slots)
            checked = _evaluate_tir_expr(resolved)
            if checked is None or not _answers_match(checked, ex.answer):
                continue
            rec = _make_trace_record(
                question=ex.question,
                topic=ex.topic,
                domain="mathematics",
                slot_question=slot_q,
                slots=slots,
                slot_expr=ex.slot_expr,
                tir_expr=resolved,
                answer=checked,
                source="ultron_math16",
                verified=True,
            )
            if _add(rec):
                builtin_kept += 1

    norm_rows, normalize_rejected = normalize_external_problem_rows(external_problems)
    teacher_name = getattr(teacher_backend, "name", None) or (
        type(teacher_backend).__name__ if teacher_backend is not None else None
    )
    for row in norm_rows:
        q = row["question"]
        gold = row["answer"]
        slot_q, slots = _bind_number_slots(q)

        # Path A: already carries a verified TIR expression
        if row.get("tir_expr"):
            use_slot_expr = row.get("slot_expr") or row["tir_expr"]
            resolved = _resolve_tir_slots(use_slot_expr, slots) if slots else use_slot_expr
            checked = _evaluate_tir_expr(resolved)
            if checked is not None and _answers_match(checked, gold):
                rec = _make_trace_record(
                    question=q,
                    topic=row["topic"],
                    domain=row["domain"],
                    slot_question=slot_q,
                    slots=slots,
                    slot_expr=use_slot_expr,
                    tir_expr=resolved,
                    answer=checked,
                    source=row["source"],
                    verified=True,
                )
                if _add(rec):
                    external_direct_kept += 1
                continue

        # Path B: try teacher best-of-N rejection sampling strictly filtered by gold + AST TIR
        if teacher_backend is not None:
            t_prompt = (
                "Convert the math word problem into a single safe Python/SymPy math expression "
                "using the delexicalized number slots v0, v1, ... shown below.\n"
                "Reply in EXACTLY two lines:\n"
                "topic: <topic>\n"
                "expr: <expression using v0, v1, ...>\n\n"
                f"Slots: {', '.join(f'v{i}={v}' for i, v in enumerate(slots)) or '(none)'}\n"
                f"Problem: {slot_q}\n"
                f"Original: {q}\n"
            )
            cands = [
                teacher_backend.generate_text(t_prompt, max_new_tokens=teacher_max_new_tokens)
                for _ in range(max(1, int(best_of_n)))
            ]
            picked = verify_and_select_candidate(
                q, cands, gold_answer=gold, default_topic=row["topic"]
            )
            if picked is not None and picked.get("verified") and picked.get("slot_expr"):
                rec = _make_trace_record(
                    question=q,
                    topic=picked["topic"],
                    domain=picked["domain"],
                    slot_question=picked["slot_question"],
                    slots=picked["slots"],
                    slot_expr=picked["slot_expr"],
                    tir_expr=picked["tir_expr"],
                    answer=picked["answer"],
                    source=f"teacher:{row['source']}",
                    verified=True,
                    teacher_model=teacher_name,
                )
                if _add(rec):
                    teacher_kept += 1
            else:
                teacher_rejected += 1

    with out_path.open("w", encoding="utf-8") as stream:
        for rec in records:
            stream.write(_json.dumps(rec, ensure_ascii=False) + "\n")

    digest = _hashlib.sha256(out_path.read_bytes()).hexdigest()
    verified_count = sum(1 for r in records if r.get("verified") is True)
    summary = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "path": str(out_path),
        "sha256": digest,
        "bytes": out_path.stat().st_size,
        "builtin_kept": builtin_kept,
        "external_direct_kept": external_direct_kept,
        "teacher_kept": teacher_kept,
        "teacher_rejected": teacher_rejected,
        "normalize_rejected": normalize_rejected,
        "total_kept": len(records),
        "verified_count": verified_count,
        "verified_rate": round(verified_count / max(len(records), 1), 6) if records else 0.0,
        "sources": source_counts,
        "seed": int(seed),
        "created_at_utc": _datetime.now(_timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    manifest_path.write_text(_json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def load_trace_jsonl(paths: str | _Path | _Sequence[str | _Path]) -> list[dict[str, _Any]]:
    """Load and lightly validate trace records from one or more JSONL files."""
    if isinstance(paths, (str, _Path)):
        file_list = [_Path(paths)]
    else:
        file_list = [_Path(p) for p in paths]
    out: list[dict[str, _Any]] = []
    for fpath in file_list:
        with fpath.open("r", encoding="utf-8") as stream:
            for line in stream:
                s = line.strip()
                if not s:
                    continue
                obj = _json.loads(s)
                if isinstance(obj, dict) and obj.get("prompt") and obj.get("target"):
                    out.append(obj)
    return out


def _detect_ddp() -> tuple[int, int, int, bool]:
    world = int(_os.environ.get("WORLD_SIZE", "1"))
    rank = int(_os.environ.get("RANK", "0"))
    local_rank = int(_os.environ.get("LOCAL_RANK", "0"))
    return rank, world, local_rank, world > 1


def train_student_from_traces(
    *,
    trace_paths: str | _Path | _Sequence[str | _Path],
    out_dir: str | _Path,
    config_name: str = "student-15m",
    optimizer_name: str | None = None,
    steps: int | None = None,
    batch_size: int | None = None,
    grad_accum: int | None = None,
    lr: float | None = None,
    weight_decay: float = 0.04,
    z_loss_coef: float = 1e-4,
    seed: int = 42,
    dtype: str = "int8",
    device: str = "auto",
    amp: str = "auto",
    verified_only: bool = True,
    checkpoint_dir: str | _Path | None = None,
    resume: bool = True,
    save_every_steps: int = 100,
    save_every_seconds: float = 900.0,
    max_session_steps: int | None = None,
    max_session_seconds: float | None = None,
    keep_checkpoints: int = 2,
    sync_manager: _Any | None = None,
    run_id: str = "hybrid-student",
    stop_check: _Callable[[], bool] | None = None,
    log_every: int = 0,
    num_threads: int | None = None,
) -> dict[str, _Any]:
    """Train a scaled looped Qwen3/GQA ``UltronLM`` student on verified TIR JSONL traces.

    Supports AMP mixed precision (``fp16`` with ``GradScaler`` on T4, ``bf16`` on
    Ampere+/Blackwell), gradient accumulation, multi-GPU ``torchrun`` DDP
    (automatically activates when ``WORLD_SIZE > 1``), ``Muon`` + ``AdamW`` hybrid
    optimization, per-row ``int8`` ``.safetensors`` export, and exact SHA-256
    auto-resumable checkpoints synced via :class:`CheckpointSyncManager`.
    """
    if config_name not in SCALED_STUDENT_CONFIGS:
        raise ValueError(f"unknown student config {config_name!r}; expected one of {tuple(SCALED_STUDENT_CONFIGS)}")
    if dtype not in ("fp32", "bf16", "fp16", "int8"):
        raise ValueError(f"unsupported export dtype {dtype!r}")
    if amp not in ("auto", "off", "fp16", "bf16"):
        raise ValueError(f"unsupported amp mode {amp!r}; expected auto|off|fp16|bf16")

    scfg = SCALED_STUDENT_CONFIGS[config_name]
    opt_kind = (optimizer_name or scfg.default_optimizer).lower().strip()
    if opt_kind not in ("muon", "adamw"):
        raise ValueError(f"unsupported optimizer_name {opt_kind!r}")

    total_steps = scfg.default_steps if steps is None else int(steps)
    micro_bs = scfg.default_batch_size if batch_size is None else max(1, int(batch_size))
    accum = scfg.default_grad_accum if grad_accum is None else max(1, int(grad_accum))
    peak_lr = scfg.default_lr if lr is None else float(lr)

    if num_threads is not None and num_threads > 0:
        _torch.set_num_threads(num_threads)

    rank, world_size, local_rank, use_ddp = _detect_ddp()
    is_main = rank == 0
    ddp_inited = False
    if use_ddp and not _torch.distributed.is_initialized():
        backend = "nccl" if _torch.cuda.is_available() else "gloo"
        _torch.distributed.init_process_group(backend=backend)
        ddp_inited = True

    try:
        if use_ddp and _torch.cuda.is_available():
            _torch.cuda.set_device(local_rank)
            train_device = _torch.device("cuda", local_rank)
        elif device == "auto":
            train_device = _torch.device("cuda" if _torch.cuda.is_available() else "cpu")
        else:
            train_device = _torch.device(device)

        amp_dtype: _torch.dtype | None = None
        if train_device.type == "cuda" and amp != "off":
            if amp == "bf16" or (amp == "auto" and _torch.cuda.is_bf16_supported()):
                amp_dtype = _torch.bfloat16
            else:
                amp_dtype = _torch.float16
        use_scaler = amp_dtype == _torch.float16

        out_path = _Path(out_dir)
        if is_main:
            out_path.mkdir(parents=True, exist_ok=True)
        ckpt_root = _Path(checkpoint_dir) if checkpoint_dir is not None else (
            _Path(sync_manager.local_dir) if sync_manager is not None else None
        )
        if is_main and ckpt_root is not None and resume and sync_manager is not None:
            sync_manager.pull_latest()
        if use_ddp:
            _torch.distributed.barrier()

        _random.seed(seed)
        _torch.manual_seed(seed)
        if _torch.cuda.is_available():
            _torch.cuda.manual_seed_all(seed)
        t_start = _time.perf_counter()

        rows = load_trace_jsonl(trace_paths)
        if verified_only:
            rows = [r for r in rows if r.get("verified") is True]
        if not rows:
            raise ValueError("no valid trace rows available for training")

        # Train (or reload on rank>0) lossless digit-isolated BPE tokenizer strictly on trace corpus
        tok_file = out_path / "tokenizer.json"
        if is_main:
            # Prefer exact tokenizer saved inside an existing verified snapshot on resume
            restored_tok = False
            if ckpt_root is not None and resume:
                latest_s = _local_latest_verified_step(ckpt_root)
                if latest_s is not None:
                    snap_tok = ckpt_root / f"step-{latest_s:07d}" / "tokenizer.json"
                    snap_tcfg = ckpt_root / f"step-{latest_s:07d}" / "tokenizer_config.json"
                    if snap_tok.is_file() and snap_tcfg.is_file():
                        _shutil.copy2(snap_tok, tok_file)
                        _shutil.copy2(snap_tcfg, out_path / "tokenizer_config.json")
                        restored_tok = True
            if not restored_tok:
                texts = [r["prompt"] + r["target"] for r in rows]
                _train_math16_hf_tokenizer(texts, vocab_size=scfg.vocab_size, out_dir=out_path)
        if use_ddp:
            _torch.distributed.barrier()

        tok = _load_hf_tokenizer(out_path)
        tpayload = _json.loads(tok_file.read_text(encoding="utf-8"))
        tvocab = tpayload["model"]["vocab"]
        actual_vocab = len(tvocab)
        special_ids = {s: tvocab[s] for s in _SPECIAL_TOKENS}
        pad_id = special_ids["<|pad|>"]
        eos_id = special_ids["<|endoftext|>"]
        im_end_id = special_ids["<|im_end|>"]

        encoded: list[tuple[list[int], list[int]]] = []
        skipped_long = 0
        for r in rows:
            p_ids = tok.encode(r["prompt"])
            t_ids = tok.encode(r["target"])
            if len(p_ids) + len(t_ids) <= scfg.context and len(t_ids) >= 1:
                encoded.append((p_ids, t_ids))
            else:
                skipped_long += 1
        if not encoded:
            raise RuntimeError(f"all {len(rows)} trace rows exceeded context={scfg.context}")

        lm_cfg = _LMConfig(
            vocab_size=actual_vocab,
            hidden_size=scfg.hidden_size,
            num_layers=scfg.num_layers,
            num_heads=scfg.num_heads,
            num_kv_heads=scfg.num_kv_heads,
            intermediate_size=scfg.intermediate_size,
            context=scfg.context,
            rope_base=scfg.rope_base,
            qk_norm=scfg.qk_norm,
            tied_embeddings=True,
        )
        raw_model = _UltronLM(lm_cfg).to(train_device)
        if scfg.layer_sharing is not None:
            s_info = _apply_layer_sharing(raw_model, scfg.layer_sharing)
            param_count = int(s_info["unique_params"])
            effective_param_count = int(s_info["effective_params"])
        else:
            param_count = sum(p.numel() for p in {id(p): p for p in raw_model.parameters()}.values())
            effective_param_count = param_count

        train_model: _torch.nn.Module = raw_model
        if use_ddp:
            # find_unused_parameters=False works with tied/shared parameters cleanly in PyTorch DDP
            ddp_kwargs: dict[str, _Any] = {"device_ids": [local_rank]} if train_device.type == "cuda" else {}
            train_model = _torch.nn.parallel.DistributedDataParallel(raw_model, **ddp_kwargs)

        muon_opt: _Muon | None = None
        if opt_kind == "muon":
            mat_p, other_p = _split_parameters(raw_model)
            embed_lr = min(0.004, max(8e-4, peak_lr * 0.20))
            muon_opt = _Muon(mat_p, lr=peak_lr, momentum=0.95, nesterov=True, weight_decay=min(weight_decay, 0.02))
            adam_opt = _torch.optim.AdamW(
                [{"params": other_p, "weight_decay": 0.0, "base_lr": embed_lr}],
                lr=embed_lr,
                betas=(0.9, 0.95),
            )
        else:
            decay_p = [p for n, p in raw_model.named_parameters() if p.ndim >= 2 and "embed" not in n]
            nodecay_p = [p for n, p in raw_model.named_parameters() if p.ndim < 2 or "embed" in n]
            adam_opt = _torch.optim.AdamW(
                [
                    {"params": decay_p, "weight_decay": weight_decay, "base_lr": peak_lr},
                    {"params": nodecay_p, "weight_decay": 0.0, "base_lr": peak_lr},
                ],
                lr=peak_lr,
                betas=(0.9, 0.95),
            )

        scaler = _torch.amp.GradScaler("cuda", enabled=use_scaler) if train_device.type == "cuda" else None
        unique_params = list({id(p): p for p in raw_model.parameters()}.values())
        opt_map: dict[str, _torch.optim.Optimizer] = {"adam": adam_opt}
        if muon_opt is not None:
            opt_map["muon"] = muon_opt

        tok_sha = _hashlib.sha256(tok_file.read_bytes()).hexdigest()
        config_fp = _hashlib.sha256(
            _json.dumps(
                {
                    "config_name": config_name,
                    "optimizer": opt_kind,
                    "actual_vocab": actual_vocab,
                    "total_steps": total_steps,
                    "micro_bs": micro_bs,
                    "grad_accum": accum,
                    "peak_lr": peak_lr,
                    "seed": seed,
                    "tokenizer_sha256": tok_sha,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:24]

        order = list(range(len(encoded)))
        batch_rng = _random.Random(seed + 101 + rank * 7919)
        batch_rng.shuffle(order)
        cursor = 0
        resumed_from_step = 0
        completed_step = 0
        initial_loss = 0.0
        final_loss = 0.0
        tokens_seen = 0
        elapsed_prior = 0.0
        loss_history: list[dict[str, _Any]] = []
        paused = False

        if ckpt_root is not None and resume and _local_latest_verified_step(ckpt_root) is not None:
            restored = _load_resumable_state(
                ckpt_root,
                model=raw_model,
                optimizers=opt_map,
                map_location=train_device,
                restore_rng=True,
                expected_fingerprint=config_fp,
                fallback_to_previous=True,
            )
            ex = restored["extra_state"]
            resumed_from_step = int(restored["step"])
            completed_step = resumed_from_step
            if rank == 0:
                order = list(ex["order"])
                cursor = int(ex["cursor"])
                batch_rng.setstate(ex["batch_rng_state"])
            else:
                # Advance deterministic shard cursor cleanly for non-zero DDP ranks
                cursor = (resumed_from_step * micro_bs * accum) % len(order)
            tokens_seen = int(ex.get("tokens_seen", 0))
            initial_loss = float(ex.get("initial_loss", 0.0))
            final_loss = float(ex.get("final_loss", 0.0))
            elapsed_prior = float(ex.get("elapsed_train_seconds", 0.0))
            loss_history = list(ex.get("loss_history", []))
            if scaler is not None and ex.get("grad_scaler") is not None:
                scaler.load_state_dict(ex["grad_scaler"])
            if is_main and sync_manager is not None:
                sync_manager.mark_saved(step=resumed_from_step)
        if use_ddp:
            _torch.distributed.barrier()

        warmup = max(1, min(total_steps // 20, 200))
        stable_end = max(warmup, int(total_steps * 0.72))
        last_save_step = resumed_from_step
        last_save_mono = _time.monotonic()

        def _persist(step_num: int, elapsed_sess: float) -> None:
            nonlocal last_save_step, last_save_mono
            if not is_main or ckpt_root is None or step_num == last_save_step:
                return
            extra: dict[str, _Any] = {
                "config_fingerprint": config_fp,
                "order": list(order),
                "cursor": int(cursor),
                "batch_rng_state": batch_rng.getstate(),
                "tokens_seen": int(tokens_seen),
                "initial_loss": float(initial_loss),
                "final_loss": float(final_loss),
                "loss_history": list(loss_history),
                "elapsed_train_seconds": float(elapsed_prior + elapsed_sess),
            }
            if scaler is not None and use_scaler:
                extra["grad_scaler"] = scaler.state_dict()
            _save_resumable_state(
                ckpt_root,
                step=step_num,
                total_steps=total_steps,
                model=raw_model,
                optimizers=opt_map,
                extra_state=extra,
                extra_files={
                    "tokenizer.json": tok_file,
                    "tokenizer_config.json": out_path / "tokenizer_config.json",
                },
                run_id=run_id,
                config_name=config_name,
                optimizer_name=opt_kind,
                seed=seed,
                loss=float(final_loss),
                keep_last=keep_checkpoints,
            )
            now_m = _time.monotonic()
            last_save_step = step_num
            last_save_mono = now_m
            if sync_manager is not None:
                sync_manager.mark_saved(step=step_num, now_monotonic=now_m)
                sync_manager.push_latest()

        def _next_microbatch() -> tuple[_torch.Tensor, _torch.Tensor, _torch.Tensor, int]:
            nonlocal cursor
            items: list[tuple[list[int], list[int]]] = []
            for _ in range(micro_bs):
                if cursor >= len(order):
                    batch_rng.shuffle(order)
                    cursor = 0
                items.append(encoded[order[cursor]])
                cursor += 1
            max_len = max(len(p) + len(t) for p, t in items)
            seq_len = max_len - 1
            xb = _torch.full((len(items), seq_len), pad_id, dtype=_torch.long)
            yb = _torch.zeros((len(items), seq_len), dtype=_torch.long)
            wb = _torch.zeros((len(items), seq_len), dtype=_torch.float32)
            toks = 0
            for ri, (p_ids, t_ids) in enumerate(items):
                full = p_ids + t_ids
                L = len(full) - 1
                xb[ri, :L] = _torch.tensor(full[:-1], dtype=_torch.long)
                start_t = max(0, len(p_ids) - 1)
                yb[ri, start_t:L] = _torch.tensor(full[start_t + 1:], dtype=_torch.long)
                wb[ri, start_t:L] = 1.0
                toks += L
            if train_device.type != "cpu":
                xb = xb.to(train_device, non_blocking=True)
                yb = yb.to(train_device, non_blocking=True)
                wb = wb.to(train_device, non_blocking=True)
            return xb, yb, wb, toks

        train_model.train()
        t_train = _time.perf_counter()
        sess_steps = 0

        for step in range(resumed_from_step + 1, total_steps + 1):
            if step <= warmup:
                lr_mult = step / warmup
            elif step <= stable_end:
                lr_mult = 1.0
            else:
                prog = (step - stable_end) / max(total_steps - stable_end, 1)
                lr_mult = 0.03 + 0.97 * 0.5 * (1.0 + _math.cos(_math.pi * prog))
            cur_lr = peak_lr * lr_mult
            if muon_opt is not None:
                for g in muon_opt.param_groups:
                    g["lr"] = cur_lr
            for g in adam_opt.param_groups:
                g["lr"] = float(g["base_lr"]) * lr_mult

            if muon_opt is not None:
                muon_opt.zero_grad(set_to_none=True)
            adam_opt.zero_grad(set_to_none=True)

            step_loss_sum = 0.0
            for micro_i in range(accum):
                xb, yb, wb, m_toks = _next_microbatch()
                tokens_seen += m_toks * world_size
                sync_ctx = (
                    train_model.no_sync()
                    if (use_ddp and micro_i < accum - 1 and hasattr(train_model, "no_sync"))
                    else _NullContext()
                )
                with sync_ctx:
                    if amp_dtype is not None:
                        with _torch.amp.autocast("cuda", dtype=amp_dtype):
                            logits, _ = train_model(xb)
                            per_tok = _F.cross_entropy(
                                logits.reshape(-1, actual_vocab), yb.reshape(-1), reduction="none"
                            )
                            w_flat = wb.reshape(-1)
                            loss = (per_tok * w_flat).sum() / w_flat.sum().clamp_min(1.0)
                            if z_loss_coef > 0.0 and (w_flat > 0).any():
                                loss = loss + z_loss_coef * _lm_z_loss(
                                    logits.reshape(-1, actual_vocab)[w_flat > 0].float()
                                )
                    else:
                        logits, _ = train_model(xb)
                        per_tok = _F.cross_entropy(
                            logits.reshape(-1, actual_vocab), yb.reshape(-1), reduction="none"
                        )
                        w_flat = wb.reshape(-1)
                        loss = (per_tok * w_flat).sum() / w_flat.sum().clamp_min(1.0)
                        if z_loss_coef > 0.0 and (w_flat > 0).any():
                            loss = loss + z_loss_coef * _lm_z_loss(
                                logits.reshape(-1, actual_vocab)[w_flat > 0]
                            )
                    step_loss_sum += float(loss.detach().item())
                    scaled_loss = loss / accum
                    if scaler is not None and use_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

            if scaler is not None and use_scaler:
                if muon_opt is not None:
                    scaler.unscale_(muon_opt)
                scaler.unscale_(adam_opt)
                _torch.nn.utils.clip_grad_norm_(unique_params, 1.0)
                if muon_opt is not None:
                    scaler.step(muon_opt)
                scaler.step(adam_opt)
                scaler.update()
            else:
                _torch.nn.utils.clip_grad_norm_(unique_params, 1.0)
                if muon_opt is not None:
                    muon_opt.step()
                adam_opt.step()

            loss_val = step_loss_sum / accum
            if step == 1:
                initial_loss = loss_val
            final_loss = loss_val
            completed_step = step
            sess_steps += 1
            elapsed_sess = _time.perf_counter() - t_train

            if is_main and (step == 1 or step == total_steps or (log_every > 0 and step % log_every == 0)):
                loss_history.append({"step": step, "loss": round(loss_val, 5), "lr": round(cur_lr, 6)})
                if log_every > 0:
                    tot_t = elapsed_prior + elapsed_sess
                    print(
                        f"[{config_name} step {step:>5}/{total_steps}] loss={loss_val:.4f} "
                        f"lr={cur_lr:.5f} tok/s={tokens_seen / max(tot_t, 1e-6):.0f} "
                        f"gpus={world_size} amp={amp_dtype or 'fp32'}",
                        flush=True,
                    )

            # Decide stop/save on rank 0 and broadcast in DDP so all ranks stay synchronized
            want_stop = False
            periodic_due = False
            if is_main and step < total_steps:
                now_m = _time.monotonic()
                want_stop = (
                    (max_session_steps is not None and sess_steps >= max_session_steps)
                    or (max_session_seconds is not None and elapsed_sess >= max_session_seconds)
                    or (stop_check is not None and bool(stop_check()))
                    or (sync_manager is not None and sync_manager.stop_requested())
                )
                if ckpt_root is not None:
                    periodic_due = (
                        (save_every_steps > 0 and (step - last_save_step) >= save_every_steps)
                        or (save_every_seconds > 0.0 and (now_m - last_save_mono) >= save_every_seconds)
                        or (sync_manager is not None and sync_manager.should_save(step=step, now_monotonic=now_m))
                    )
            if use_ddp:
                flags = _torch.tensor(
                    [1 if want_stop else 0, 1 if periodic_due else 0],
                    dtype=_torch.int64,
                    device=train_device,
                )
                _torch.distributed.broadcast(flags, src=0)
                want_stop = bool(flags[0].item())
                periodic_due = bool(flags[1].item())

            if want_stop and step < total_steps:
                if is_main:
                    _persist(step, elapsed_sess)
                if use_ddp:
                    _torch.distributed.barrier()
                paused = True
                break
            if periodic_due and step < total_steps:
                if is_main:
                    _persist(step, elapsed_sess)
                if use_ddp:
                    _torch.distributed.barrier()

        elapsed_sess = _time.perf_counter() - t_train
        train_seconds = round(elapsed_prior + elapsed_sess, 3)

        if paused:
            return {
                "config_name": config_name,
                "optimizer": opt_kind,
                "world_size": world_size,
                "device": str(train_device),
                "amp": str(amp_dtype or "fp32"),
                "paused": True,
                "resumed_from_step": resumed_from_step,
                "completed_step": completed_step,
                "steps": total_steps,
                "param_count": param_count,
                "effective_param_count": effective_param_count,
                "tokens_seen": tokens_seen,
                "trace_examples": len(encoded),
                "skipped_long_traces": skipped_long,
                "initial_loss": round(initial_loss, 6),
                "final_loss": round(final_loss, 6),
                "loss_history": loss_history,
                "train_seconds": train_seconds,
                "sync_events": list(sync_manager.events) if (is_main and sync_manager is not None) else [],
                "checksum_problems": 0,
            }

        if is_main and ckpt_root is not None and completed_step > last_save_step:
            _persist(completed_step, elapsed_sess)
        if use_ddp:
            _torch.distributed.barrier()

        weight_bytes = 0
        efficiency: dict[str, _Any] = {}
        checksum_problems = 0
        roundtrip_diff = 0.0
        if is_main:
            quant_mode = "int8" if dtype == "int8" else None
            exp_dtype = {
                "fp32": _torch.float32,
                "bf16": _torch.bfloat16,
                "fp16": _torch.float16,
                "int8": _torch.float32,
            }[dtype]
            raw_model.eval()
            wpath = _export_ultron_lm_to_hf(
                raw_model,
                out_path,
                dtype=exp_dtype,
                eos_token_ids=[eos_id, im_end_id],
                pad_token_id=pad_id,
                layer_sharing=scfg.layer_sharing,
                quantize=quant_mode,
                ultron_metadata={
                    "config_name": config_name,
                    "optimizer": opt_kind,
                    "prompt_style": "slot_chatml_v2",
                    "param_count": param_count,
                    "effective_param_count": effective_param_count,
                    "steps": total_steps,
                    "micro_batch_size": micro_bs,
                    "grad_accum": accum,
                    "world_size": world_size,
                    "seed": seed,
                    "trace_examples": len(encoded),
                    "verified_only": bool(verified_only),
                    "trained_at_utc": _datetime.now(_timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
            )
            weight_bytes = wpath.stat().st_size
            tcfg_p = out_path / "tokenizer_config.json"
            tcfg = _json.loads(tcfg_p.read_text(encoding="utf-8"))
            tcfg["model_max_length"] = scfg.context
            tcfg_p.write_text(_json.dumps(tcfg, indent=2) + "\n", encoding="utf-8")

            efficiency = _compute_weight_efficiency_metrics(out_path)
            with _torch.no_grad():
                probe = _torch.tensor([tok.encode(_format_compact_prompt("[slots=2] Find gcd(v0, v1)."))], dtype=_torch.long)
                mem_l, _ = raw_model(probe.to(train_device))
                rel_u = _load_into_ultron_lm(out_path)
                rel_l, _ = rel_u(probe)
                roundtrip_diff = float((mem_l.cpu().float() - rel_l.float()).abs().max().item())

        report = {
            "origin": "trained_from_scratch_by_ultron_hybrid_distill",
            "config_name": config_name,
            "optimizer": opt_kind,
            "prompt_style": "slot_chatml_v2",
            "world_size": world_size,
            "device": str(train_device),
            "amp": str(amp_dtype or "fp32"),
            "paused": False,
            "resumed_from_step": resumed_from_step,
            "completed_step": completed_step,
            "steps": total_steps,
            "micro_batch_size": micro_bs,
            "grad_accum": accum,
            "effective_batch_size": micro_bs * accum * world_size,
            "actual_vocab_size": actual_vocab,
            "param_count": param_count,
            "effective_param_count": effective_param_count,
            "export_dtype": dtype,
            "weight_bytes": weight_bytes,
            "efficiency": efficiency,
            "trace_examples": len(encoded),
            "skipped_long_traces": skipped_long,
            "verified_only": bool(verified_only),
            "tokens_seen": tokens_seen,
            "initial_loss": round(initial_loss, 6),
            "final_loss": round(final_loss, 6),
            "loss_history": loss_history,
            "train_seconds": train_seconds,
            "total_seconds": round(_time.perf_counter() - t_start, 3),
            "max_export_roundtrip_diff": roundtrip_diff,
            "sync_events": list(sync_manager.events) if (is_main and sync_manager is not None) else [],
        }
        if is_main:
            (out_path / "training_card.json").write_text(_json.dumps(report, indent=2) + "\n", encoding="utf-8")
            _write_checksums(out_path)
            checksum_problems = len(_verify_checksums(out_path))
        report["checksum_problems"] = checksum_problems
        return report
    finally:
        if ddp_inited and _torch.distributed.is_initialized():
            _torch.distributed.destroy_process_group()


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_exc: object) -> None:
        return None


def finetune_teacher_lora(
    *,
    base_model_id: str,
    trace_paths: str | _Path | _Sequence[str | _Path],
    out_dir: str | _Path,
    max_steps: int = 300,
    batch_size: int = 2,
    grad_accum: int = 8,
    lr: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_seq_len: int = 512,
    load_in_4bit: bool = True,
    seed: int = 42,
) -> dict[str, _Any]:
    """Optional GPU QLoRA/LoRA teacher fine-tuning on verified TIR traces.

    Lazy-imports ``transformers`` and ``peft`` (plus ``bitsandbytes`` when
    ``load_in_4bit=True``) so CPU CI environments need zero extra packages.
    """
    try:
        from peft import LoraConfig, get_peft_model  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "teacher LoRA fine-tuning requires 'transformers' and 'peft' "
            "(pip install transformers peft bitsandbytes accelerate)"
        ) from exc

    rows = [r for r in load_trace_jsonl(trace_paths) if r.get("verified") is True]
    if not rows:
        raise ValueError("no verified trace rows available for teacher fine-tuning")

    out_path = _Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    _random.seed(seed)
    _torch.manual_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, _Any] = {"device_map": "auto"}
    used_4bit = False
    if load_in_4bit and _torch.cuda.is_available():
        try:
            import importlib.util as _ilu

            if _ilu.find_spec("bitsandbytes") is not None:
                from transformers import BitsAndBytesConfig  # type: ignore

                compute_dt = _torch.bfloat16 if _torch.cuda.is_bf16_supported() else _torch.float16
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dt,
                )
                used_4bit = True
        except ImportError:
            used_4bit = False
    if not used_4bit:
        model_kwargs["torch_dtype"] = _torch.bfloat16 if (
            _torch.cuda.is_available() and _torch.cuda.is_bf16_supported()
        ) else (_torch.float16 if _torch.cuda.is_available() else _torch.float32)

    base = AutoModelForCausalLM.from_pretrained(base_model_id, **model_kwargs)
    if used_4bit:
        from peft import prepare_model_for_kbit_training  # type: ignore

        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    elif hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable()
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:
        if p.dtype != _torch.float32:
            p.data = p.data.float()
    opt = _torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    order = list(range(len(rows)))
    rng = _random.Random(seed)
    rng.shuffle(order)
    cursor = 0
    model.train()
    dev = next(model.parameters()).device
    use_cuda_amp = _torch.cuda.is_available() and dev.type == "cuda"
    amp_dt = _torch.bfloat16 if (use_cuda_amp and _torch.cuda.is_bf16_supported()) else _torch.float16
    scaler = _torch.amp.GradScaler("cuda", enabled=use_cuda_amp and amp_dt == _torch.float16) if use_cuda_amp else None
    t0 = _time.perf_counter()
    first_loss = 0.0
    last_loss = 0.0

    for step in range(1, max_steps + 1):
        opt.zero_grad(set_to_none=True)
        acc_loss = 0.0
        for _ in range(max(1, grad_accum)):
            batch_txt = []
            for _ in range(max(1, batch_size)):
                if cursor >= len(order):
                    rng.shuffle(order)
                    cursor = 0
                r = rows[order[cursor]]
                cursor += 1
                batch_txt.append(
                    f"Problem: {r['slot_question']}\n"
                    f"Slots: {', '.join(f'v{i}={v}' for i, v in enumerate(r.get('slots', [])))}\n"
                    f"topic: {r['topic']}\nexpr: {r['slot_expr']}\n\\boxed{{{r['answer']}}}"
                    + (tokenizer.eos_token or "")
                )
            enc = tokenizer(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_seq_len,
            ).to(dev)
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            if use_cuda_amp:
                with _torch.amp.autocast("cuda", dtype=amp_dt):
                    out = model(**enc, labels=labels)
            else:
                out = model(**enc, labels=labels)
            acc_loss += float(out.loss.detach().item())
            scaled = out.loss / max(1, grad_accum)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(opt)
            _torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            _torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
        last_loss = acc_loss / max(1, grad_accum)
        if step == 1:
            first_loss = last_loss
        if step == 1 or step == max_steps or step % 25 == 0:
            print(f"[teacher-lora step {step:>4}/{max_steps}] loss={last_loss:.4f}", flush=True)

    model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))
    summary = {
        "base_model_id": base_model_id,
        "adapter_dir": str(out_path),
        "steps": int(max_steps),
        "verified_traces": len(rows),
        "trainable_params": sum(p.numel() for p in trainable),
        "initial_loss": round(first_loss, 5),
        "final_loss": round(last_loss, 5),
        "seconds": round(_time.perf_counter() - t0, 2),
    }
    (out_path / "lora_summary.json").write_text(_json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


class HybridMathCascade:
    """Three-tier solver: exact SymPy -> native ULTRON student TIR -> teacher best-of-N.

    Strict provenance rule: ``verified=True`` is returned **only** when Tier 1's
    deterministic exact SymPy/Python engine solves the query. Both Tier 2 and
    Tier 3 return ``verified=False`` because English-to-formula translation is
    learned, even though emitted ``expr:`` lines are safely executed via AST TIR.
    """

    def __init__(
        self,
        *,
        student_backend: _Any | None = None,
        teacher_backend: _Any | None = None,
        teacher_best_of_n: int = 4,
        use_deterministic: bool = True,
    ) -> None:
        self.student_backend = student_backend
        self.teacher_backend = teacher_backend
        self.teacher_best_of_n = max(1, int(teacher_best_of_n))
        self.use_deterministic = bool(use_deterministic)

    def answer(
        self,
        question: str,
        *,
        student_max_new_tokens: int = 64,
        teacher_max_new_tokens: int = 256,
    ) -> CascadeResult:
        if not isinstance(question, str) or not question.strip():
            return CascadeResult(False, False, "none", "invalid_input", "mathematics", "arithmetic", None, None, None, ())

        cls = _classify_topic(question)
        domain, topic = cls.domain, cls.topic

        # Tier 1: Deterministic exact SymPy/Python solver (verified=True)
        if self.use_deterministic:
            det = _solve_math_deterministic(question)
            if det.solved:
                return CascadeResult(
                    solved=True,
                    verified=True,
                    tier="deterministic",
                    status=det.status,
                    domain=det.domain,
                    topic=det.topic,
                    answer=det.answer,
                    expr=None,
                    model_used="sympy_exact",
                    steps=tuple(det.steps),
                )
            domain, topic = det.domain, det.topic

        notes: list[str] = []

        # Tier 2: Fast native from-scratch ULTRON student (MIT int8 TIR, verified=False)
        if self.student_backend is not None and domain == "mathematics":
            slot_q, slots = _bind_number_slots(question)
            s_prompt = _format_compact_prompt(f"[slots={len(slots)}] {slot_q}")
            s_raw = self.student_backend.generate_text(s_prompt, max_new_tokens=student_max_new_tokens)
            picked = verify_and_select_candidate(question, [s_raw], gold_answer=None, default_topic=topic)
            if picked is not None and picked.get("tir_expr") is not None:
                s_name = getattr(self.student_backend, "name", "ultron-native-student")
                return CascadeResult(
                    solved=True,
                    verified=False,
                    tier="student_tir",
                    status="student_tir_answer",
                    domain=domain,
                    topic=picked["topic"],
                    answer=picked["answer"],
                    expr=picked["tir_expr"],
                    model_used=str(s_name),
                    steps=(f"student({s_name}) slot_expr={picked['slot_expr']} => {picked['tir_expr']} = {picked['answer']}",),
                )
            notes.append("tier2 student_tir rejected invalid/unsafe expression; escalating")

        # Tier 3: Strong pretrained / LoRA-tuned teacher with best-of-N TIR consensus (verified=False)
        if self.teacher_backend is not None:
            t_prompt = _format_chat_prompt(question, domain=domain, topic=topic)
            cands = [
                self.teacher_backend.generate_text(t_prompt, max_new_tokens=teacher_max_new_tokens)
                for _ in range(self.teacher_best_of_n)
            ]
            picked = verify_and_select_candidate(question, cands, gold_answer=None, default_topic=topic)
            if picked is not None:
                t_name = getattr(self.teacher_backend, "name", "pretrained-teacher")
                notes.append(
                    f"teacher({t_name}) consensus {picked['votes']}/{picked['total_candidates']} "
                    f"(rejected={picked['rejected_unsafe_or_invalid']})"
                )
                return CascadeResult(
                    solved=True,
                    verified=False,
                    tier="teacher_best_of_n",
                    status="teacher_consensus_answer",
                    domain=domain,
                    topic=picked["topic"],
                    answer=picked["answer"],
                    expr=picked.get("tir_expr"),
                    model_used=str(t_name),
                    steps=tuple(notes),
                    teacher_votes=int(picked["votes"]),
                    teacher_samples=int(picked["total_candidates"]),
                )
            notes.append("tier3 teacher emitted no valid candidate")

        return CascadeResult(
            solved=False,
            verified=False,
            tier="none",
            status="needs_weights" if (self.student_backend is None and self.teacher_backend is None) else "invalid_model_expr",
            domain=domain,
            topic=topic,
            answer=None,
            expr=None,
            model_used=None,
            steps=tuple(notes) or ("no verified solver or neural backend produced a valid answer",),
        )


def run_hybrid_pipeline_benchmark(work_dir: str | _Path) -> dict[str, _Any]:
    """Fast, deterministic end-to-end verification of all 3 hybrid pipeline stages."""
    from safetensors.torch import load_file as _load_sf

    root = _Path(work_dir)
    if root.exists():
        _shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    # 1. Verified trace harvest (built-in Math-16 + mock teacher best-of-2 rejection sampling)
    class _BenchBackend:
        def __init__(self, name: str, table: dict[str, list[str]]) -> None:
            self.name = name
            self._table = table
            self._i: dict[str, int] = {}

        def generate_text(self, prompt: str, *, max_new_tokens: int = 128) -> str:  # noqa: ARG002
            for k, vals in self._table.items():
                if k in prompt:
                    j = self._i.get(k, 0)
                    self._i[k] = j + 1
                    return vals[j % len(vals)]
            return ""

    trace_path = root / "verified_traces.jsonl"
    harvest = harvest_verified_traces(
        trace_path,
        include_math16=True,
        math16_per_family=2,
        external_problems=[
            {"question": "A depot ships 14 pallets of 8 laptops each. Total laptops?", "answer": "112", "source": "bench"},
            {"question": "Bad probe 7 and 3.", "answer": "999", "source": "bench"},
        ],
        teacher_backend=_BenchBackend("bench-teacher", {
            "pallets": ["expr: v0 + v1", "topic: arithmetic\nexpr: v0 * v1\n\\boxed{112}"],
            "Bad probe": ["expr: eval('999')", "expr: v0 - v1"],
        }),
        best_of_n=2,
        seed=42,
    )

    # 2. Scaled student training with Muon + grad_accum=2 + int8 + exact resume across wipe+pull
    ref_out = root / "ref"
    res_out = root / "res"
    ckpt_a = root / "ckpt_a"
    ckpt_b = root / "ckpt_b"
    remote = root / "remote"
    common = dict(
        trace_paths=[trace_path],
        config_name="student-smoke",
        optimizer_name="muon",
        steps=4,
        batch_size=4,
        grad_accum=2,
        lr=0.015,
        seed=42,
        dtype="int8",
        device="cpu",
        amp="off",
    )
    ref = train_student_from_traces(out_dir=ref_out, **common)
    backend = _LocalDirSyncBackend(remote, keep_last=2)
    mgr_a = _CheckpointSyncManager(ckpt_a, backends=[backend], save_every_steps=2)
    train_student_from_traces(out_dir=res_out, checkpoint_dir=ckpt_a, resume=True, max_session_steps=2, sync_manager=mgr_a, **common)
    _shutil.rmtree(ckpt_a)
    mgr_b = _CheckpointSyncManager(ckpt_b, backends=[backend], save_every_steps=4)
    res = train_student_from_traces(out_dir=res_out, checkpoint_dir=ckpt_b, resume=True, sync_manager=mgr_b, **common)

    t_ref = _load_sf(str(ref_out / "model.safetensors"), device="cpu")
    t_res = _load_sf(str(res_out / "model.safetensors"), device="cpu")
    max_w_diff = max(float((t_ref[k].float() - t_res[k].float()).abs().max().item()) for k in t_ref)

    # 3. 3-tier cascade routing check
    cascade = HybridMathCascade(
        student_backend=_BenchBackend("bench-student", {
            "trapezoid": ["topic: geometry\nexpr: (v0 + v1) * v2 / 2"],
            "jacket": ["expr: __import__('os').system('no')"],
        }),
        teacher_backend=_BenchBackend("bench-teacher", {
            "jacket": [
                "topic: arithmetic\nexpr: v0 * (100 - v1) / 100",
                "topic: arithmetic\nexpr: v0 - v1",
                "topic: arithmetic\nexpr: v0 * (100 - v1) / 100",
            ],
        }),
        teacher_best_of_n=3,
    )
    c1 = cascade.answer("A train travels 270 km in 3 hours. What is its average speed?")
    c2 = cascade.answer("Weird trapezoid with bases 12 and 28 and altitude 9, area?")
    c3 = cascade.answer("A jacket costs 400 dollars with 25 percent off. Final cost?")
    checks = [
        c1.solved and c1.verified and c1.tier == "deterministic",
        c2.solved and (not c2.verified) and c2.tier == "student_tir" and c2.answer == "180",
        c3.solved and (not c3.verified) and c3.tier == "teacher_best_of_n" and c3.answer == "300" and c3.teacher_votes == 2,
    ]
    p62 = count_scaled_student_params(SCALED_STUDENT_CONFIGS["student-62m"])
    p33 = count_scaled_student_params(SCALED_STUDENT_CONFIGS["student-33m"])
    p15 = count_scaled_student_params(SCALED_STUDENT_CONFIGS["student-15m"])

    return {
        "traces_total_kept": int(harvest["total_kept"]),
        "teacher_kept": int(harvest["teacher_kept"]),
        "teacher_rejected": int(harvest["teacher_rejected"]),
        "verified_trace_rate": float(harvest["verified_rate"]),
        "resume_max_weight_diff": float(max_w_diff),
        "resume_max_loss_diff": float(abs(ref["final_loss"] - res["final_loss"])),
        "cascade_checks_passed": int(sum(checks)),
        "cascade_checks_total": len(checks),
        "cascade_routing_accuracy": float(sum(checks) / len(checks)),
        "student_15m_unique_params": int(p15["unique_params"]),
        "student_33m_effective_params": int(p33["effective_params"]),
        "student_62m_unique_params": int(p62["unique_params"]),
        "student_62m_effective_params": int(p62["effective_params"]),
        "checksum_problems": int(ref["checksum_problems"]) + int(res["checksum_problems"]),
    }


__all__ = [
    "CascadeResult",
    "HybridMathCascade",
    "SCALED_STUDENT_CONFIGS",
    "ScaledStudentConfig",
    "TRACE_SCHEMA_VERSION",
    "count_scaled_student_params",
    "finetune_teacher_lora",
    "harvest_verified_traces",
    "load_trace_jsonl",
    "normalize_external_problem_rows",
    "run_hybrid_pipeline_benchmark",
    "train_student_from_traces",
    "verify_and_select_candidate",
]
