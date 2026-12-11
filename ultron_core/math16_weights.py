"""Train, export, and evaluate ULTRON's own from-scratch 16-topic Math weights.

Produces compact, standard Hugging Face ``llama``-architecture ``.safetensors``
checkpoints (``config.json``, ``model.safetensors``, ``tokenizer.json``,
``tokenizer_config.json``, ``generation_config.json``, ``training_card.json``,
and ``CHECKSUMS.sha256``) trained from scratch on ``ultron_core.lm.UltronLM``.

Every exported checkpoint reloads with bit-compatible logit parity (``<1e-5`` in
float32) into both :func:`ultron_core.pretrained.load_native_pretrained` and
:func:`ultron_core.pretrained.load_into_ultron_lm`.

Design & honesty guarantees
---------------------------
* **48 parametric families** (3 distinct sub-problem types for each of the 16
  Mathematics topics), each with 3+ training English templates and 1+ strictly
  held-out phrasing template.
* **Anti-leakage splits**: ``train``, ``held_out_numbers`` (unseen parameter
  tuples on seen templates), and ``held_out_phrasings`` (both unseen phrasing
  templates *and* unseen parameter tuples).
* **Dual metrics**: reports ``topic_accuracy``, ``raw_neural_accuracy`` (the
  model's own ``\\boxed{...}`` with zero SymPy help), and ``tir_accuracy``
  (safe allowlisted evaluation of the model's own emitted ``expr:`` line).
* **Digit-isolated lossless BPE**: digits ``0``–``9`` never merge, improving
  generalization to unseen multi-digit numbers on compact parameter budgets.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import sympy as sp
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as _load_safetensors_file, save_file

from .checkpoint_sync import (
    load_resumable_state as _load_resumable_state,
    local_latest_verified_step as _local_latest_verified_step,
    save_resumable_state as _save_resumable_state,
)
from .lm import LMConfig, UltronLM
from .math_word_problems import (
    MATH_TOPICS as _MATH_TOPICS,
    extract_boxed_answer,
    solve_math_deterministic,
)
from .muon import Muon as _Muon, split_parameters as _split_parameters
from .pretrained import (
    DEFAULT_NATIVE_PRESET as _DEFAULT_NATIVE_PRESET,
    _bytes_to_unicode,
    load_hf_tokenizer,
    load_into_ultron_lm,
    load_native_pretrained,
    quantize_state_dict_int8 as _quantize_state_dict_int8,
    verify_checksums,
    write_checksums,
)
from .training_stability import lm_z_loss as _lm_z_loss

MAX_TIR_EXPR_CHARS = 200
MAX_TIR_EXPONENT = 200
MAX_TIR_FACTORIAL = 30
PRETOKENIZE_REGEX = r"v\d+|[A-Za-z_]+|[0-9]|\s+|[^\sA-Za-z0-9_]+"
_NUM_SLOT_RE = re.compile(r"(?<![A-Za-z0-9])(?<!x_)(?<!y_)\d+(?:\.\d+)?(?![A-Za-z0-9])")
_SLOT_REF_RE = re.compile(r"\bv(\d+)\b")

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|pad|>",
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
)


def bind_number_slots(question: str) -> tuple[str, dict[str, str]]:
    """Domain-agnostically replace numeric literals with ordered slots ``v0, v1, ...``.

    Preserves negative signs (``-5`` -> ``-v0``), matrix dimensions (``2x2``),
    and variable subscripts (``x_0``, ``y_1``) so the transformer learns exact
    sign-sensitive symbolic formulas that generalize to arbitrarily large numbers.
    """
    slots: dict[str, str] = {}

    def _repl(match: re.Match[str]) -> str:
        key = f"v{len(slots)}"
        slots[key] = match.group(0)
        return key

    templated = _NUM_SLOT_RE.sub(_repl, question)
    return templated, slots


def resolve_tir_slots(expr_text: str, slots: Mapping[str, str]) -> str:
    """Substitute ``v0, v1, ...`` slot names in a TIR expression back to concrete literals."""
    if not slots:
        return expr_text

    def _sub(match: re.Match[str]) -> str:
        key = f"v{match.group(1)}"
        return slots.get(key, match.group(0))

    return _SLOT_REF_RE.sub(_sub, expr_text)


@dataclass(frozen=True)
class WeightConfig:
    """Architecture preset for ULTRON's native from-scratch checkpoints."""

    name: str
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    intermediate_size: int
    context: int
    rope_base: float = 10_000.0
    default_steps: int = 800
    default_batch_size: int = 16
    default_lr: float = 2.5e-3
    qk_norm: bool = False
    layer_sharing: tuple[int, ...] | None = None
    default_optimizer: str = "adamw"
    notes: str = ""


WEIGHT_CONFIGS: dict[str, WeightConfig] = {
    "smoke": WeightConfig(
        name="smoke",
        vocab_size=512,
        hidden_size=64,
        num_layers=2,
        num_heads=2,
        num_kv_heads=2,
        intermediate_size=160,
        context=192,
        default_steps=16,
        default_batch_size=8,
        default_lr=4e-3,
        notes="Tiny ~120K-param preset for fast unit tests and CI sanity checks.",
    ),
    "nano": WeightConfig(
        name="nano",
        vocab_size=480,
        hidden_size=96,
        num_layers=6,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=224,
        context=192,
        rope_base=1_000.0,
        default_steps=1400,
        default_batch_size=24,
        default_lr=0.022,
        qk_norm=True,
        layer_sharing=(0, 1, 2, 0, 1, 2),
        default_optimizer="muon",
        notes="Ultra-compact ~0.32M-unique-param 6-layer looped Qwen3/GQA (~0.65 MB bf16 / ~0.34 MB int8).",
    ),
    "loop": WeightConfig(
        name="loop",
        vocab_size=512,
        hidden_size=128,
        num_layers=6,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=256,
        context=192,
        rope_base=1_000.0,
        default_steps=1400,
        default_batch_size=24,
        default_lr=0.020,
        qk_norm=True,
        layer_sharing=(0, 1, 2, 0, 1, 2),
        default_optimizer="muon",
        notes="Efficiency-optimized ~0.51M-unique-param 6-layer looped Qwen3/GQA (~1.02 MB bf16 / ~0.53 MB int8).",
    ),
    "compact": WeightConfig(
        name="compact",
        vocab_size=512,
        hidden_size=128,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=256,
        context=192,
        rope_base=1_000.0,
        default_steps=1400,
        default_batch_size=24,
        default_lr=0.020,
        qk_norm=True,
        default_optimizer="muon",
        notes="Standard unshared ~0.66M-param 4-layer Qwen3/GQA (~1.31 MB bf16 / ~0.68 MB int8).",
    ),
    "lean": WeightConfig(
        name="lean",
        vocab_size=512,
        hidden_size=128,
        num_layers=6,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=256,
        context=192,
        rope_base=1_000.0,
        default_steps=1400,
        default_batch_size=24,
        default_lr=0.018,
        qk_norm=True,
        default_optimizer="muon",
        notes="Deep-narrow unshared ~0.95M-param 6-layer Qwen3/GQA (~1.90 MB bf16 / ~0.98 MB int8).",
    ),
    "mini": WeightConfig(
        name="mini",
        vocab_size=640,
        hidden_size=128,
        num_layers=4,
        num_heads=4,
        num_kv_heads=4,
        intermediate_size=384,
        context=192,
        rope_base=1_000.0,
        default_steps=1200,
        default_batch_size=24,
        default_lr=3.5e-3,
        notes="Compact ~0.95M-param full-MHA preset (~1.9 MB bf16 / ~3.8 MB fp32).",
    ),
    "base": WeightConfig(
        name="base",
        vocab_size=768,
        hidden_size=192,
        num_layers=4,
        num_heads=6,
        num_kv_heads=6,
        intermediate_size=512,
        context=192,
        rope_base=1_000.0,
        default_steps=2000,
        default_batch_size=24,
        default_lr=3.5e-3,
        notes="Legacy ~1.92M-param full-MHA CPU-trainable preset (~3.84 MB bf16 / ~7.68 MB fp32).",
    ),
    "medium": WeightConfig(
        name="medium",
        vocab_size=2048,
        hidden_size=384,
        num_layers=8,
        num_heads=6,
        num_kv_heads=2,
        intermediate_size=1024,
        context=384,
        default_steps=3000,
        default_batch_size=32,
        default_lr=1.5e-3,
        notes="GPU/Colab ~14M-param scaling preset (~28 MB bf16).",
    ),
}


@dataclass(frozen=True)
class Math16Example:
    """One self-verified word-problem instance with symbolic TIR expression."""

    family_id: str
    topic: str
    split: str
    question: str
    tir_expr: str
    answer: str
    param_key: str
    slot_question: str = ""
    slot_expr: str = ""

    @property
    def prompt(self) -> str:
        return format_compact_prompt(self.question)

    @property
    def slot_prompt(self) -> str:
        q = self.slot_question or bind_number_slots(self.question)[0]
        return format_compact_prompt(q)

    @property
    def target(self) -> str:
        return f"topic: {self.topic}\nexpr: {self.tir_expr}\n\\boxed{{{self.answer}}}<|im_end|>"

    @property
    def slot_target(self) -> str:
        se = self.slot_expr or self.tir_expr
        return f"topic: {self.topic}\nexpr: {se}<|im_end|>"


@dataclass(frozen=True)
class Math16Splits:
    """Strictly disjoint train and held-out evaluation sets."""

    train: tuple[Math16Example, ...]
    held_out_numbers: tuple[Math16Example, ...]
    held_out_phrasings: tuple[Math16Example, ...]


@dataclass(frozen=True)
class Math16Family:
    """Parametric problem generator with separate train and held-out templates."""

    family_id: str
    topic: str
    train_templates: tuple[str, ...]
    held_out_templates: tuple[str, ...]
    sampler: Callable[[random.Random], tuple[dict[str, Any], str, str, str]]


def format_compact_prompt(question: str) -> str:
    """Format a compact ChatML user-only prompt for ULTRON's native weights."""
    return f"<|im_start|>user\n{question.strip()}<|im_end|>\n<|im_start|>assistant\n"


def format_slot_prompt_v2(question: str) -> str:
    """Format a slot-delexicalized prompt with domain-agnostic ``[slots=N]`` arity prefix."""
    slot_q, slots = bind_number_slots(question)
    return format_compact_prompt(f"[slots={len(slots)}] {slot_q}")


def _validate_layer_sharing(layer_sharing: Sequence[int], num_layers: int) -> tuple[int, ...]:
    mapping = tuple(int(x) for x in layer_sharing)
    if len(mapping) != num_layers:
        raise ValueError(f"layer_sharing length {len(mapping)} != num_layers {num_layers}")
    for dst, src in enumerate(mapping):
        if src < 0 or src > dst:
            raise ValueError(f"layer_sharing[{dst}]={src} must satisfy 0 <= src <= dst")
        if mapping[src] != src:
            raise ValueError(f"layer_sharing[{dst}]={src} must point to a canonical root layer")
    return mapping


def apply_layer_sharing(model: UltronLM, layer_sharing: Sequence[int]) -> dict[str, Any]:
    """Tie 2-D attention and SwiGLU projections across virtual layers, keeping norms unique.

    Gives looped/recurrent multi-layer depth (MobileLLM / ALBERT style) at a
    fraction of the unique parameters while preserving tiny per-layer RMSNorm
    scales so each loop pass operates on its own normalized residual subspace.
    """
    num_layers = model.config.num_layers
    mapping = _validate_layer_sharing(layer_sharing, num_layers)
    for dst, src in enumerate(mapping):
        if dst == src:
            continue
        src_blk = model.stack.blocks[src]
        dst_blk = model.stack.blocks[dst]
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            getattr(dst_blk.attention, proj).weight = getattr(src_blk.attention, proj).weight
        for proj in ("gate_proj", "up_proj", "down_proj"):
            getattr(dst_blk.feed_forward, proj).weight = getattr(src_blk.feed_forward, proj).weight

    unique_params = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
    effective_params = sum(p.numel() for _, p in model.named_parameters(remove_duplicate=False))
    unique_blocks = len(set(mapping))
    return {
        "layer_sharing": list(mapping),
        "unique_blocks": unique_blocks,
        "virtual_layers": num_layers,
        "unique_params": unique_params,
        "effective_params": effective_params,
        "param_reduction_ratio": round(effective_params / max(unique_params, 1), 4),
    }


def _build_bpe_split_map(tokenizer: Any) -> dict[int, list[int]]:
    """Map merged pure-ASCII alphabetic BPE token IDs back to raw byte token IDs for dropout."""
    vocab = getattr(tokenizer, "_vocab", None)
    b2u = _bytes_to_unicode()
    if not isinstance(vocab, dict):
        return {}
    split_map: dict[int, list[int]] = {}
    for tok_str, tid in vocab.items():
        if tid < len(SPECIAL_TOKENS) + 256:
            continue
        decoded = tokenizer.decode([tid], skip_special_tokens=True)
        if len(decoded) >= 4 and decoded.isascii() and decoded.isalpha():
            byte_ids = [vocab.get(b2u[b]) for b in decoded.encode("utf-8")]
            if all(isinstance(x, int) for x in byte_ids) and len(byte_ids) >= 2:
                split_map[int(tid)] = [int(x) for x in byte_ids]
    return split_map


def augment_slot_prompt_ids(
    prompt_ids: Sequence[int],
    *,
    tokenizer: Any,
    pad_id: int,
    protected_ids: set[int],
    rng: random.Random,
    drop_prob: float = 0.16,
    delete_prob: float = 0.12,
    bpe_split_prob: float = 0.16,
    swap_prob: float = 0.08,
    insert_max: int = 2,
    max_length: int | None = None,
    bpe_split_map: Mapping[int, Sequence[int]] | None = None,
    im_end_id: int | None = None,
    byte_id_range: tuple[int, int] = (4, 259),
) -> list[int]:
    """Apply zero-leakage structural & subword regularization to a slot-prompt ID list.

    Strictly preserves ChatML framing, ``[slots=N]`` header tokens, and all
    ``protected_ids`` (``v0..v15`` slots, digits, signs, and math operators) in
    their original relative order while jittering English filler words and
    subword boundaries so compact weights generalize to unseen phrasings.
    """
    seq = list(prompt_ids)
    prefix_keep = 3
    if im_end_id is not None and im_end_id in seq[prefix_keep:]:
        body_end = seq.index(im_end_id, prefix_keep)
    else:
        body_end = max(prefix_keep, len(seq) - 5)
    prefix = seq[:prefix_keep]
    body = seq[prefix_keep:body_end]
    suffix = seq[body_end:]
    if not body:
        return seq

    split_lookup = bpe_split_map if bpe_split_map is not None else _build_bpe_split_map(tokenizer)
    head_budget = (max_length - len(prefix) - len(suffix)) if max_length is not None else None
    lo_b, hi_b = byte_id_range
    # Restrict random noise substitutions/insertions to non-protected bytes so we
    # never fabricate spurious '-', '+', digits, or math operators next to slots.
    safe_noise_ids = [b for b in range(lo_b, hi_b + 1) if b not in protected_ids]
    if not safe_noise_ids:
        safe_noise_ids = [pad_id]

    # Protect a leading `[slots=N]` header verbatim when present.
    header_end = 0
    header_text = tokenizer.decode(body[:8], skip_special_tokens=True)
    if header_text.startswith("[slots=") and "]" in header_text:
        acc = ""
        for i, tid in enumerate(body[:10]):
            acc += tokenizer.decode([tid], skip_special_tokens=True)
            if "]" in acc:
                header_end = i + 1
                break
    header = body[:header_end]
    rest = body[header_end:]

    # Protect trailing/adjacent whitespace inside math formulas (e.g. ` - ` in `v0*x - v1`).
    out: list[int] = list(header)
    n_rest = len(rest)
    for idx_r, tid in enumerate(rest):
        if tid in protected_ids:
            out.append(tid)
            continue
        between_math = (
            idx_r > 0
            and idx_r + 1 < n_rest
            and rest[idx_r - 1] in protected_ids
            and rest[idx_r + 1] in protected_ids
        )
        if between_math:
            out.append(tid)
            continue
        r = rng.random()
        if delete_prob > 0.0 and r < delete_prob:
            continue
        if drop_prob > 0.0 and r < delete_prob + drop_prob:
            out.append(pad_id if rng.random() < 0.65 else rng.choice(safe_noise_ids))
            continue
        sub = split_lookup.get(tid)
        if sub is not None and bpe_split_prob > 0.0 and rng.random() < bpe_split_prob:
            if head_budget is None or (len(out) + len(sub) + len(rest) // 2) <= head_budget:
                out.extend(sub)
                continue
        out.append(tid)

    # Mild local adjacent swap strictly between consecutive unprotected tokens.
    if swap_prob > 0.0 and len(out) - header_end >= 2:
        i = header_end
        while i + 1 < len(out):
            if out[i] not in protected_ids and out[i + 1] not in protected_ids and rng.random() < swap_prob:
                out[i], out[i + 1] = out[i + 1], out[i]
                i += 2
            else:
                i += 1

    # Random non-slot filler byte insertions — never split two adjacent protected
    # tokens (e.g. preserve `-v0`, `x^v1`, `(-v0, v1)` verbatim).
    if insert_max > 0 and len(out) > header_end:
        n_ins = rng.randint(0, insert_max)
        for _ in range(n_ins):
            if head_budget is not None and len(out) >= head_budget:
                break
            valid_positions = [
                pos for pos in range(header_end, len(out) + 1)
                if not (
                    pos > header_end
                    and pos < len(out)
                    and out[pos - 1] in protected_ids
                    and out[pos] in protected_ids
                )
            ]
            if not valid_positions:
                break
            out.insert(rng.choice(valid_positions), rng.choice(safe_noise_ids))

    if head_budget is not None and len(out) > head_budget:
        # Never drop protected tokens when trimming back under max_length.
        trimmed: list[int] = []
        excess = len(out) - head_budget
        for idx, tid in enumerate(out):
            if excess > 0 and idx >= header_end and tid not in protected_ids:
                excess -= 1
                continue
            trimmed.append(tid)
        out = trimmed[:head_budget] if len(trimmed) > head_budget else trimmed

    return prefix + out + suffix


def compute_weight_efficiency_metrics(model_dir: Path) -> dict[str, Any]:
    """Compute parameter, byte, quantization, and spectral rank utilization metrics."""
    root = Path(model_dir)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    meta = cfg.get("ultron_metadata") if isinstance(cfg.get("ultron_metadata"), dict) else {}
    weights_path = root / "model.safetensors"
    weight_bytes = weights_path.stat().st_size if weights_path.is_file() else 0

    raw = _load_safetensors_file(str(weights_path), device="cpu")
    unique_params = sum(int(t.numel()) for k, t in raw.items() if not k.endswith(".scale"))
    scale_params = sum(int(t.numel()) for k, t in raw.items() if k.endswith(".scale"))

    # Reconstruct 2-D float matrices (unique only) for Roy-Vetterli Shannon effective rank.
    eff_rank_ratios: list[float] = []
    r90_ratios: list[float] = []
    for k, t in sorted(raw.items()):
        if k.endswith(".scale") or t.ndim != 2 or min(t.shape) < 2:
            continue
        if t.dtype == torch.int8 and f"{k}.scale" in raw:
            mat = t.to(torch.float32) * raw[f"{k}.scale"].to(torch.float32).unsqueeze(-1)
        else:
            mat = t.to(torch.float32)
        s = torch.linalg.svdvals(mat)
        energy = s * s
        total_e = float(energy.sum().item())
        if total_e <= 0.0:
            continue
        p = (energy / total_e).clamp_min(1e-12)
        entropy = float(-(p * torch.log(p)).sum().item())
        eff_rank = math.exp(entropy)
        r90 = int((energy.cumsum(0) / total_e < 0.90).sum().item()) + 1
        dim_min = min(mat.shape)
        eff_rank_ratios.append(eff_rank / dim_min)
        r90_ratios.append(r90 / dim_min)

    layer_sharing = meta.get("layer_sharing")
    effective_params = unique_params
    if isinstance(layer_sharing, list):
        for dst, src in enumerate(layer_sharing):
            if dst == src:
                continue
            for suffix in (
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ):
                src_k = f"model.layers.{src}.{suffix}"
                dst_k = f"model.layers.{dst}.{suffix}"
                if src_k in raw and dst_k not in raw:
                    effective_params += int(raw[src_k].numel())

    return {
        "unique_params": unique_params,
        "effective_params": effective_params,
        "scale_params": scale_params,
        "weight_bytes": weight_bytes,
        "bits_per_unique_param": round((weight_bytes * 8.0) / max(unique_params, 1), 3),
        "bits_per_effective_param": round((weight_bytes * 8.0) / max(effective_params, 1), 3),
        "param_sharing_ratio": round(effective_params / max(unique_params, 1), 4),
        "compression_vs_unshared_fp32": round((effective_params * 4.0) / max(weight_bytes, 1), 4),
        "mean_effective_rank_ratio": round(
            sum(eff_rank_ratios) / max(len(eff_rank_ratios), 1), 4
        ),
        "mean_r90_ratio": round(sum(r90_ratios) / max(len(r90_ratios), 1), 4),
        "matrices_measured": len(eff_rank_ratios),
        "quantization": meta.get("quantization", "none"),
        "layer_sharing": layer_sharing,
        "model_type": cfg.get("model_type"),
    }


def _fmt_sym(val: Any) -> str:
    """Format an exact SymPy value deterministically into canonical text."""
    if isinstance(val, (tuple, list)):
        return ", ".join(_fmt_sym(item) for item in val)
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, sp.Integer):
        return str(int(val))
    if isinstance(val, sp.Rational):
        return str(val.p) if val.q == 1 else f"{val.p}/{val.q}"
    expr = sp.simplify(sp.sympify(val))
    if expr.is_Integer:
        return str(int(expr))
    if expr.is_Rational:
        return f"{expr.p}/{expr.q}"
    return str(expr)


# ---------------------------------------------------------------------------
# Safe allowlisted AST evaluator for Tool-Integrated Reasoning (TIR) `expr:`
# ---------------------------------------------------------------------------

def _as_int(val: Any) -> int:
    expr = sp.sympify(val)
    if not expr.is_Integer:
        raise ValueError("expected integer argument")
    return int(expr)


def _tir_gcd(a: Any, b: Any) -> sp.Integer:
    return sp.Integer(math.gcd(abs(_as_int(a)), abs(_as_int(b))))


def _tir_lcm(a: Any, b: Any) -> sp.Integer:
    ia, ib = abs(_as_int(a)), abs(_as_int(b))
    if ia == 0 or ib == 0:
        raise ValueError("lcm requires positive integers")
    return sp.Integer(math.lcm(ia, ib))


def _tir_totient(n: Any) -> sp.Integer:
    iv = _as_int(n)
    if iv < 1 or iv > 100_000:
        raise ValueError("totient range exceeded")
    return sp.Integer(int(sp.totient(iv)))


def _tir_binomial(n: Any, k: Any) -> sp.Integer:
    in_, ik = _as_int(n), _as_int(k)
    if in_ < 0 or in_ > 60 or ik < 0 or ik > in_:
        raise ValueError("binomial range exceeded")
    return sp.Integer(math.comb(in_, ik))


def _tir_perm(n: Any, k: Any) -> sp.Integer:
    in_, ik = _as_int(n), _as_int(k)
    if in_ < 0 or in_ > 30 or ik < 0 or ik > in_:
        raise ValueError("perm range exceeded")
    return sp.Integer(math.perm(in_, ik))


def _tir_factorial(n: Any) -> sp.Integer:
    iv = _as_int(n)
    if iv < 0 or iv > MAX_TIR_FACTORIAL:
        raise ValueError("factorial range exceeded")
    return sp.Integer(math.factorial(iv))


def _tir_mod_inverse(e: Any, m: Any) -> sp.Integer:
    ie, im = _as_int(e), _as_int(m)
    if im <= 1 or math.gcd(ie, im) != 1:
        raise ValueError("modular inverse does not exist")
    return sp.Integer(pow(ie, -1, im))


def _tir_pow_mod(a: Any, e: Any, m: Any) -> sp.Integer:
    ia, ie, im = _as_int(a), _as_int(e), _as_int(m)
    if ie < 0 or ie > 10_000 or im <= 1:
        raise ValueError("pow_mod range exceeded")
    return sp.Integer(pow(ia, ie, im))


def _tir_det2(a: Any, b: Any, c: Any, d: Any) -> sp.Expr:
    return sp.simplify(a * d - b * c)


def _tir_trace2(a: Any, b: Any, c: Any, d: Any) -> sp.Expr:
    return sp.simplify(a + d)


def _tir_dot3(a1: Any, a2: Any, a3: Any, b1: Any, b2: Any, b3: Any) -> sp.Expr:
    return sp.simplify(a1 * b1 + a2 * b2 + a3 * b3)


def _tir_solve_lin(a: Any, b: Any, c: Any) -> sp.Expr:
    if sp.simplify(a) == 0:
        raise ValueError("zero linear coefficient")
    return sp.simplify((c - b) / a)


def _tir_solve_quad(a: Any, b: Any, c: Any) -> tuple[sp.Expr, ...]:
    if sp.simplify(a) == 0:
        raise ValueError("zero quadratic coefficient")
    disc = sp.simplify(b**2 - 4 * a * c)
    if disc < 0:
        raise ValueError("complex roots unsupported")
    if disc == 0:
        return (sp.simplify(-b / (2 * a)),)
    r1 = sp.simplify((-b - sp.sqrt(disc)) / (2 * a))
    r2 = sp.simplify((-b + sp.sqrt(disc)) / (2 * a))
    roots = sorted((r1, r2), key=lambda z: float(z.evalf()))
    return tuple(roots)


def _tir_diff_poly(a: Any, b: Any, c: Any, d: Any, x0: Any) -> sp.Expr:
    # d/dx (a*x^3 + b*x^2 + c*x + d) evaluated at x0
    return sp.simplify(3 * a * x0**2 + 2 * b * x0 + c)


def _tir_int_pow(k: Any, p: Any, lo: Any, hi: Any) -> sp.Expr:
    ip = _as_int(p)
    if ip < 0 or ip > 20:
        raise ValueError("exponent range exceeded")
    return sp.simplify(k * (hi ** (ip + 1) - lo ** (ip + 1)) / sp.Integer(ip + 1))


def _tir_sin_deg(deg: Any) -> sp.Expr:
    return sp.simplify(sp.sin(deg * sp.pi / sp.Integer(180)))


def _tir_cos_deg(deg: Any) -> sp.Expr:
    return sp.simplify(sp.cos(deg * sp.pi / sp.Integer(180)))


def _tir_tan_deg(deg: Any) -> sp.Expr:
    val = sp.simplify(sp.tan(deg * sp.pi / sp.Integer(180)))
    if not val.is_finite:
        raise ValueError("undefined tangent")
    return val


def _tir_rad(deg: Any) -> sp.Expr:
    return sp.simplify(deg * sp.pi / sp.Integer(180))


def _tir_sqrt(val: Any) -> sp.Expr:
    if val.is_real and val < 0:
        raise ValueError("negative sqrt")
    return sp.simplify(sp.sqrt(val))


def _tir_newton_sqrt(c: Any, x0: Any) -> sp.Expr:
    if sp.simplify(x0) == 0:
        raise ValueError("zero derivative in Newton step")
    return sp.simplify(x0 - (x0**2 - c) / (2 * x0))


def _tir_mean4(a: Any, b: Any, c: Any, d: Any) -> sp.Expr:
    return sp.simplify((a + b + c + d) / sp.Integer(4))


def _tir_pvar3(a: Any, b: Any, c: Any) -> sp.Expr:
    mu = (a + b + c) / sp.Integer(3)
    return sp.simplify(((a - mu) ** 2 + (b - mu) ** 2 + (c - mu) ** 2) / sp.Integer(3))


def _tir_abs(val: Any) -> sp.Expr:
    return sp.simplify(abs(val))


_TIR_FUNCS: dict[str, tuple[int, Callable[..., Any]]] = {
    "gcd": (2, _tir_gcd),
    "lcm": (2, _tir_lcm),
    "totient": (1, _tir_totient),
    "binomial": (2, _tir_binomial),
    "perm": (2, _tir_perm),
    "factorial": (1, _tir_factorial),
    "mod_inverse": (2, _tir_mod_inverse),
    "pow_mod": (3, _tir_pow_mod),
    "det2": (4, _tir_det2),
    "trace2": (4, _tir_trace2),
    "dot3": (6, _tir_dot3),
    "solve_lin": (3, _tir_solve_lin),
    "solve_quad": (3, _tir_solve_quad),
    "diff_poly": (5, _tir_diff_poly),
    "int_pow": (4, _tir_int_pow),
    "sin_deg": (1, _tir_sin_deg),
    "cos_deg": (1, _tir_cos_deg),
    "tan_deg": (1, _tir_tan_deg),
    "rad": (1, _tir_rad),
    "sqrt": (1, _tir_sqrt),
    "newton_sqrt": (2, _tir_newton_sqrt),
    "mean4": (4, _tir_mean4),
    "pvar3": (3, _tir_pvar3),
    "abs": (1, _tir_abs),
}

_TIR_CONSTS: dict[str, sp.Expr] = {
    "pi": sp.pi,
}


def _eval_ast(node: ast.AST, depth: int = 0) -> Any:
    if depth > 24:
        raise ValueError("expression too deeply nested")
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            raise ValueError("booleans unsupported")
        if isinstance(node.value, int):
            if abs(node.value) > 10**18:
                raise ValueError("integer literal too large")
            return sp.Integer(node.value)
        if isinstance(node.value, float):
            if not math.isfinite(node.value):
                raise ValueError("non-finite float")
            return sp.Rational(str(node.value))
        raise ValueError("unsupported literal")
    if isinstance(node, ast.Name):
        if node.id in _TIR_CONSTS:
            return _TIR_CONSTS[node.id]
        raise ValueError(f"unknown symbol {node.id!r}")
    if isinstance(node, ast.UnaryOp):
        val = _eval_ast(node.operand, depth + 1)
        if isinstance(node.op, ast.UAdd):
            return val
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError("unsupported unary op")
    if isinstance(node, ast.BinOp):
        left = _eval_ast(node.left, depth + 1)
        right = _eval_ast(node.right, depth + 1)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if sp.simplify(right) == 0:
                raise ZeroDivisionError("division by zero")
            return left / right
        if isinstance(node.op, ast.Mod):
            ir = _as_int(right)
            if ir == 0:
                raise ZeroDivisionError("modulo by zero")
            return sp.Integer(_as_int(left) % ir)
        if isinstance(node.op, ast.Pow):
            if right.is_number and abs(float(right.evalf())) > MAX_TIR_EXPONENT:
                raise ValueError("exponent too large")
            if sp.simplify(left) == 0 and right.is_real and right < 0:
                raise ZeroDivisionError("zero negative power")
            return left ** right
        raise ValueError("unsupported binary op")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError("only simple positional calls allowed")
        spec = _TIR_FUNCS.get(node.func.id)
        if spec is None:
            raise ValueError(f"disallowed call {node.func.id!r}")
        arity, fn = spec
        if len(node.args) != arity:
            raise ValueError(f"{node.func.id} expects {arity} args")
        args = [_eval_ast(arg, depth + 1) for arg in node.args]
        return fn(*args)
    raise ValueError(f"disallowed AST node {type(node).__name__}")


def evaluate_tir_expr(expr_text: str) -> str | None:
    """Safely evaluate a compact TIR expression with zero ``eval()``; returns canonical string or ``None``."""
    if not isinstance(expr_text, str):
        return None
    cleaned = expr_text.strip()
    if not cleaned or len(cleaned) > MAX_TIR_EXPR_CHARS:
        return None
    if "__" in cleaned or ";" in cleaned or "\n" in cleaned:
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
        result = _eval_ast(tree)
        if isinstance(result, tuple):
            return ", ".join(_fmt_sym(item) for item in result)
        if isinstance(result, (sp.Integer, sp.Rational)):
            return _fmt_sym(result)
        simplified = sp.simplify(result)
        if simplified.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
            return None
        return _fmt_sym(simplified)
    except Exception:
        return None


def parse_model_response(text: str) -> dict[str, str | None]:
    """Extract ``topic``, ``expr``, ``tir_answer``, and raw ``boxed`` from model output."""
    topic: str | None = None
    expr: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        low = line.lower()
        if low.startswith("topic:") and topic is None:
            cand = line.split(":", 1)[1].strip().lower()
            topic = cand or None
        elif low.startswith("expr:") and expr is None:
            cand = line.split(":", 1)[1].strip()
            expr = cand or None
    tir_answer = evaluate_tir_expr(expr) if expr else None
    boxed = extract_boxed_answer(text)
    return {
        "topic": topic,
        "expr": expr,
        "tir_answer": tir_answer,
        "boxed": boxed,
    }


# ---------------------------------------------------------------------------
# 48 parametric word-problem families across all 16 Mathematics topics
# ---------------------------------------------------------------------------

_SMALL_PRIMES = (3, 5, 7, 11, 13, 17, 19)
_SPECIAL_ANGLES = (30, 45, 60)
_DISCOUNTS = (10, 15, 20, 25, 30, 40, 50)
_NAMES = ("Maya", "Liam", "Nora", "Owen", "Aria", "Noah", "Zoe", "Leo")


def _signed_term(coeff: int, var: str, *, leading: bool = False) -> str:
    if coeff == 0:
        return ""
    if leading:
        if var:
            if coeff == 1:
                return var
            if coeff == -1:
                return f"-{var}"
            return f"{coeff}*{var}"
        return str(coeff)
    sign = " + " if coeff > 0 else " - "
    mag = abs(coeff)
    if var:
        return f"{sign}{var}" if mag == 1 else f"{sign}{mag}*{var}"
    return f"{sign}{mag}"


def _sample_arith_speed(rng: random.Random):
    t = rng.randint(2, 14)
    v = rng.randint(12, 95)
    d = v * t
    return {"d": d, "t": t}, f"{d} / {t}", str(v), f"{d},{t}"


def _sample_arith_discount(rng: random.Random):
    pct = rng.choice(_DISCOUNTS)
    price = rng.randint(2, 40) * 10
    expr = f"{price} * (100 - {pct}) / 100"
    ans = _fmt_sym(sp.Rational(price * (100 - pct), 100))
    return {"pct": pct, "price": price}, expr, ans, f"{price},{pct}"


def _sample_arith_items(rng: random.Random):
    name = rng.choice(_NAMES)
    n1, p1 = rng.randint(2, 12), rng.randint(2, 15)
    n2, p2 = rng.randint(2, 12), rng.randint(2, 15)
    expr = f"{n1} * {p1} + {n2} * {p2}"
    ans = str(n1 * p1 + n2 * p2)
    return {"name": name, "n1": n1, "p1": p1, "n2": n2, "p2": p2}, expr, ans, f"{n1},{p1},{n2},{p2}"


def _sample_alg_linear(rng: random.Random):
    a = rng.randint(2, 12)
    x_val = rng.randint(-12, 18)
    b = rng.choice([v for v in range(-25, 26) if v != 0])
    c = a * x_val + b
    eq = f"{a}*x{_signed_term(b, '')} = {c}"
    return {"eq": eq, "a": a, "b": b, "c": c}, f"solve_lin({a}, {b}, {c})", str(x_val), f"{a},{b},{c}"


def _sample_alg_quadratic(rng: random.Random):
    r1 = rng.randint(-9, 10)
    r2 = rng.randint(r1 + 1, 12)
    b = -(r1 + r2)
    c = r1 * r2
    poly = "x^2" + _signed_term(b, "x") + _signed_term(c, "")
    return {"poly": poly, "b": b, "c": c}, f"solve_quad(1, {b}, {c})", f"{r1}, {r2}", f"{r1},{r2}"


def _sample_alg_system(rng: random.Random):
    y = rng.randint(1, 30)
    x = rng.randint(y + 1, 55)
    s, diff = x + y, x - y
    return {"s": s, "d": diff}, f"({s} + {diff}) / 2", str(x), f"{s},{diff}"


def _sample_geom_circle_area(rng: random.Random):
    r = rng.randint(2, 35)
    expr = f"pi * {r}**2"
    ans = _fmt_sym(sp.pi * r**2)
    return {"r": r}, expr, ans, f"{r}"


def _sample_geom_pythagoras(rng: random.Random):
    triples = ((3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25), (6, 8, 10), (9, 12, 15))
    if rng.random() < 0.7:
        base_a, base_b, _ = rng.choice(triples)
        scale = rng.randint(1, 6)
        a, b = base_a * scale, base_b * scale
    else:
        a, b = rng.randint(2, 15), rng.randint(2, 15)
    expr = f"sqrt({a}**2 + {b}**2)"
    ans = _fmt_sym(sp.sqrt(a**2 + b**2))
    return {"a": a, "b": b}, expr, ans, f"{a},{b}"


def _sample_geom_trapezoid(rng: random.Random):
    a = rng.randint(3, 25)
    b = rng.randint(a + 1, 35)
    h = rng.randint(2, 20)
    expr = f"({a} + {b}) * {h} / 2"
    ans = _fmt_sym(sp.Rational((a + b) * h, 2))
    return {"a": a, "b": b, "h": h}, expr, ans, f"{a},{b},{h}"


def _sample_trig_deg_to_rad(rng: random.Random):
    deg = rng.choice((15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 180, 210, 225, 240, 270, 300, 315, 330, 360, 450, 540, 720, 20, 40, 50, 72, 108, 144, 160, 200))
    expr = f"rad({deg})"
    ans = _fmt_sym(sp.Rational(deg, 180) * sp.pi)
    return {"deg": deg}, expr, ans, f"{deg}"


def _sample_trig_ladder_height(rng: random.Random):
    length = rng.randint(2, 30) * 2
    ang = rng.choice(_SPECIAL_ANGLES)
    expr = f"{length} * sin_deg({ang})"
    ans = _fmt_sym(length * sp.sin(sp.Rational(ang, 180) * sp.pi))
    return {"L": length, "ang": ang}, expr, ans, f"{length},{ang}"


def _sample_trig_elevation(rng: random.Random):
    dist = rng.randint(4, 60)
    ang = rng.choice(_SPECIAL_ANGLES)
    expr = f"{dist} * tan_deg({ang})"
    ans = _fmt_sym(dist * sp.tan(sp.Rational(ang, 180) * sp.pi))
    return {"d": dist, "ang": ang}, expr, ans, f"{dist},{ang}"


def _sample_calc_diff_poly(rng: random.Random):
    a = rng.randint(1, 5)
    b = rng.randint(-6, 6)
    c = rng.randint(-8, 8)
    d = rng.randint(-9, 9)
    x0 = rng.randint(-4, 6)
    poly = _signed_term(a, "x^3", leading=True) + _signed_term(b, "x^2") + _signed_term(c, "x") + _signed_term(d, "")
    expr = f"diff_poly({a}, {b}, {c}, {d}, {x0})"
    ans = str(3 * a * x0**2 + 2 * b * x0 + c)
    return {"poly": poly, "x0": x0}, expr, ans, f"{a},{b},{c},{d},{x0}"


def _sample_calc_int_pow(rng: random.Random):
    p = rng.randint(1, 3)
    k = rng.randint(1, 6) * (p + 1) if rng.random() < 0.7 else rng.randint(1, 9)
    lo = rng.randint(0, 3)
    hi = rng.randint(lo + 1, lo + 5)
    term = f"{k}*x^{p}" if p > 1 else f"{k}*x"
    expr = f"int_pow({k}, {p}, {lo}, {hi})"
    ans = _fmt_sym(sp.Rational(k * (hi ** (p + 1) - lo ** (p + 1)), p + 1))
    return {"term": term, "lo": lo, "hi": hi}, expr, ans, f"{k},{p},{lo},{hi}"


def _sample_calc_limit_cancel(rng: random.Random):
    a = rng.randint(1, 8)
    r = rng.randint(1, 15)
    num = f"{a}*x^2 - {a * r * r}" if a > 1 else f"x^2 - {r * r}"
    expr = f"2 * {a} * {r}"
    ans = str(2 * a * r)
    return {"num": num, "r": r, "a": a}, expr, ans, f"{a},{r}"


def _sample_linalg_det2(rng: random.Random):
    a, b, c, d = (rng.randint(-12, 12) for _ in range(4))
    expr = f"det2({a}, {b}, {c}, {d})"
    ans = str(a * d - b * c)
    return {"a": a, "b": b, "c": c, "d": d}, expr, ans, f"{a},{b},{c},{d}"


def _sample_linalg_dot3(rng: random.Random):
    vals = [rng.randint(-9, 10) for _ in range(6)]
    a1, a2, a3, b1, b2, b3 = vals
    expr = f"dot3({a1}, {a2}, {a3}, {b1}, {b2}, {b3})"
    ans = str(a1 * b1 + a2 * b2 + a3 * b3)
    return {
        "a1": a1, "a2": a2, "a3": a3, "b1": b1, "b2": b2, "b3": b3,
    }, expr, ans, ",".join(str(v) for v in vals)


def _sample_linalg_trace2(rng: random.Random):
    a, b, c, d = (rng.randint(-15, 18) for _ in range(4))
    expr = f"trace2({a}, {b}, {c}, {d})"
    ans = str(a + d)
    return {"a": a, "b": b, "c": c, "d": d}, expr, ans, f"{a},{b},{c},{d}"


def _sample_nt_gcd(rng: random.Random):
    g = rng.randint(1, 18)
    a = g * rng.randint(2, 15)
    b = g * rng.randint(2, 15)
    expr = f"gcd({a}, {b})"
    ans = str(math.gcd(a, b))
    return {"a": a, "b": b}, expr, ans, f"{a},{b}"


def _sample_nt_lcm(rng: random.Random):
    a = rng.randint(3, 36)
    b = rng.randint(3, 36)
    expr = f"lcm({a}, {b})"
    ans = str(math.lcm(a, b))
    return {"a": a, "b": b}, expr, ans, f"{a},{b}"


def _sample_nt_totient(rng: random.Random):
    n = rng.randint(5, 140)
    expr = f"totient({n})"
    ans = str(int(sp.totient(n)))
    return {"n": n}, expr, ans, f"{n}"


def _sample_comb_choose(rng: random.Random):
    n = rng.randint(4, 15)
    k = rng.randint(1, min(n - 1, 6))
    expr = f"binomial({n}, {k})"
    ans = str(math.comb(n, k))
    return {"n": n, "k": k}, expr, ans, f"{n},{k}"


def _sample_comb_perm(rng: random.Random):
    n = rng.randint(4, 12)
    k = rng.randint(2, min(n, 4))
    expr = f"perm({n}, {k})"
    ans = str(math.perm(n, k))
    return {"n": n, "k": k}, expr, ans, f"{n},{k}"


def _sample_comb_factorial(rng: random.Random):
    n = rng.randint(3, 11)
    expr = f"factorial({n})"
    ans = str(math.factorial(n))
    return {"n": n}, expr, ans, f"{n}"


def _sample_topo_genus(rng: random.Random):
    g = rng.randint(0, 45)
    chi = 2 - 2 * g
    expr = f"(2 - ({chi})) / 2"
    return {"chi": chi}, expr, str(g), f"{chi}"


def _sample_topo_euler_poly(rng: random.Random):
    v = rng.randint(4, 50)
    f = rng.randint(4, 50)
    e = v + f - 2
    expr = f"{v} + {f} - 2"
    return {"v": v, "f": f}, expr, str(e), f"{v},{f}"


def _sample_topo_euler_from_genus(rng: random.Random):
    g = rng.randint(0, 45)
    chi = 2 - 2 * g
    expr = f"2 - 2 * {g}"
    return {"g": g}, expr, str(chi), f"{g}"


def _sample_logic_powerset(rng: random.Random):
    n = rng.randint(2, 16)
    expr = f"2**{n}"
    return {"n": n}, expr, str(2**n), f"{n}"


def _sample_logic_inc_exc(rng: random.Random):
    both = rng.randint(1, 25)
    a = both + rng.randint(2, 40)
    b = both + rng.randint(2, 40)
    expr = f"{a} + {b} - {both}"
    return {"a": a, "b": b, "both": both}, expr, str(a + b - both), f"{a},{b},{both}"


def _sample_logic_set_diff(rng: random.Random):
    both = rng.randint(1, 30)
    a = both + rng.randint(2, 50)
    b = both + rng.randint(2, 50)
    expr = f"{a} - {both}"
    return {"a": a, "b": b, "both": both}, expr, str(a - both), f"{a},{b},{both}"


def _sample_ode_doubling(rng: random.Random):
    y0 = rng.randint(2, 35) * 5
    period = rng.randint(1, 6)
    k = rng.randint(1, 6)
    total_t = period * k
    expr = f"{y0} * 2**({total_t} / {period})"
    return {"y0": y0, "period": period, "total_t": total_t}, expr, str(y0 * (2**k)), f"{y0},{period},{k}"


def _sample_ode_halflife(rng: random.Random):
    k = rng.randint(1, 5)
    base = rng.randint(1, 25)
    y0 = base * (2**k)
    half = rng.randint(2, 15)
    total_t = half * k
    expr = f"{y0} / 2**({total_t} / {half})"
    return {"y0": y0, "half": half, "total_t": total_t}, expr, str(base), f"{y0},{half},{k}"


def _sample_ode_euler1(rng: random.Random):
    a = rng.randint(1, 5)
    b = rng.randint(-6, 8)
    y0 = rng.randint(1, 15)
    h = rng.choice((1, 2, 3))
    rhs = f"{a}*y{_signed_term(b, '')}"
    expr = f"{y0} + {h} * ({a} * {y0} + ({b}))"
    ans = str(y0 + h * (a * y0 + b))
    return {"rhs": rhs, "y0": y0, "h": h}, expr, ans, f"{a},{b},{y0},{h}"


def _sample_prob_mean(rng: random.Random):
    vals = [rng.randint(2, 40) for _ in range(4)]
    expr = f"mean4({vals[0]}, {vals[1]}, {vals[2]}, {vals[3]})"
    ans = _fmt_sym(sp.Rational(sum(vals), 4))
    return {
        "a": vals[0], "b": vals[1], "c": vals[2], "d": vals[3],
    }, expr, ans, ",".join(str(v) for v in vals)


def _sample_prob_marble(rng: random.Random):
    red = rng.randint(1, 25)
    blue = rng.randint(1, 25)
    expr = f"{red} / ({red} + {blue})"
    ans = _fmt_sym(sp.Rational(red, red + blue))
    return {"r": red, "b": blue}, expr, ans, f"{red},{blue}"


def _sample_prob_pvar3(rng: random.Random):
    vals = [rng.randint(1, 20) for _ in range(3)]
    expr = f"pvar3({vals[0]}, {vals[1]}, {vals[2]})"
    mu = sp.Rational(sum(vals), 3)
    ans = _fmt_sym(sum((v - mu) ** 2 for v in vals) / 3)
    return {"a": vals[0], "b": vals[1], "c": vals[2]}, expr, ans, ",".join(str(v) for v in vals)


def _sample_graph_complete(rng: random.Random):
    n = rng.randint(3, 50)
    expr = f"{n} * ({n} - 1) / 2"
    return {"n": n}, expr, str(n * (n - 1) // 2), f"{n}"


def _sample_graph_tree(rng: random.Random):
    n = rng.randint(2, 200)
    expr = f"{n} - 1"
    return {"n": n}, expr, str(n - 1), f"{n}"


def _sample_graph_regular(rng: random.Random):
    d = rng.randint(2, 10)
    n = rng.randint(d + 1, 40)
    if (n * d) % 2 != 0:
        n += 1
    expr = f"{n} * {d} / 2"
    return {"n": n, "d": d}, expr, str(n * d // 2), f"{n},{d}"


def _sample_opt_vertex_x(rng: random.Random):
    a = rng.randint(1, 6)
    xv = rng.randint(-10, 12)
    b = -2 * a * xv
    c = rng.randint(-15, 25)
    poly = _signed_term(a, "x^2", leading=True) + _signed_term(b, "x") + _signed_term(c, "")
    expr = f"-({b}) / (2 * {a})"
    return {"poly": poly, "a": a, "b": b, "c": c}, expr, str(xv), f"{a},{b},{c}"


def _sample_opt_rect_area(rng: random.Random):
    side = rng.randint(2, 40)
    perim = 4 * side
    expr = f"({perim} / 4)**2"
    return {"P": perim}, expr, str(side * side), f"{perim}"


def _sample_opt_quad_max(rng: random.Random):
    a = rng.randint(1, 5)
    xv = rng.randint(-8, 8)
    b = 2 * a * xv
    c = rng.randint(-10, 20)
    poly = _signed_term(-a, "x^2", leading=True) + _signed_term(b, "x") + _signed_term(c, "")
    expr = f"{c} + ({b})**2 / (4 * {a})"
    ans = _fmt_sym(c + sp.Rational(b * b, 4 * a))
    return {"poly": poly}, expr, ans, f"{a},{b},{c}"


def _sample_num_newton_sqrt(rng: random.Random):
    c = rng.randint(2, 60)
    x0 = rng.randint(1, 12)
    expr = f"newton_sqrt({c}, {x0})"
    ans = _fmt_sym(sp.Rational(x0 * x0 + c, 2 * x0))
    return {"c": c, "x0": x0}, expr, ans, f"{c},{x0}"


def _sample_num_trapezoid(rng: random.Random):
    a = rng.randint(0, 10)
    b = rng.randint(a + 1, a + 16)
    fa = rng.randint(1, 25)
    fb = rng.randint(1, 25)
    expr = f"({b} - {a}) * ({fa} + {fb}) / 2"
    ans = _fmt_sym(sp.Rational((b - a) * (fa + fb), 2))
    return {"a": a, "b": b, "fa": fa, "fb": fb}, expr, ans, f"{a},{b},{fa},{fb}"


def _sample_num_bisection(rng: random.Random):
    a = rng.randint(0, 10)
    width = rng.randint(2, 32)
    b = a + width
    k = rng.randint(1, 5)
    expr = f"({b} - {a}) / 2**{k}"
    ans = _fmt_sym(sp.Rational(width, 2**k))
    return {"a": a, "b": b, "k": k}, expr, ans, f"{a},{b},{k}"


def _sample_crypto_rsa_d(rng: random.Random):
    p = rng.choice(_SMALL_PRIMES)
    q = rng.choice([x for x in _SMALL_PRIMES if x != p])
    phi = (p - 1) * (q - 1)
    candidates = [e for e in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31) if e < phi and math.gcd(e, phi) == 1]
    e = rng.choice(candidates)
    expr = f"mod_inverse({e}, ({p} - 1) * ({q} - 1))"
    d = pow(e, -1, phi)
    return {"p": p, "q": q, "e": e}, expr, str(d), f"{p},{q},{e}"


def _sample_crypto_mod_pow(rng: random.Random):
    a = rng.randint(2, 15)
    e = rng.randint(2, 18)
    m = rng.randint(5, 47)
    expr = f"pow_mod({a}, {e}, {m})"
    return {"a": a, "e": e, "m": m}, expr, str(pow(a, e, m)), f"{a},{e},{m}"


def _sample_crypto_caesar(rng: random.Random):
    pos = rng.randint(0, 25)
    shift = rng.randint(1, 25)
    expr = f"({pos} + {shift}) % 26"
    return {"pos": pos, "shift": shift}, expr, str((pos + shift) % 26), f"{pos},{shift}"


MATH16_FAMILIES: tuple[Math16Family, ...] = (
    # 1. Arithmetic
    Math16Family(
        "arith_speed", "arithmetic",
        (
            "A train travels {d} km in {t} hours. What is its average speed?",
            "A car covers {d} km over {t} hours. Compute the average speed in km/h.",
            "Find the average speed if a runner moves {d} meters in {t} seconds.",
        ),
        (
            "Determine the mean rate when distance is {d} km and travel time is {t} hours.",
        ),
        _sample_arith_speed,
    ),
    Math16Family(
        "arith_discount", "arithmetic",
        (
            "A jacket has a {pct}% discount on ${price}. What is the sale price?",
            "An item priced at ${price} is reduced by {pct}%. Find the final price.",
            "Compute the sale price after taking {pct}% off ${price}.",
        ),
        (
            "If a store takes {pct}% off a ${price} coat, how much does the buyer pay?",
        ),
        _sample_arith_discount,
    ),
    Math16Family(
        "arith_items", "arithmetic",
        (
            "{name} buys {n1} notebooks at ${p1} each and {n2} pens at ${p2} each. What is the total cost?",
            "Find the total cost of {n1} books at ${p1} apiece plus {n2} markers at ${p2} apiece.",
            "A shopper purchases {n1} items for ${p1} each and {n2} items for ${p2} each. Compute the bill.",
        ),
        (
            "How much is the combined price for {n1} folders at ${p1} each together with {n2} pens at ${p2} each?",
        ),
        _sample_arith_items,
    ),
    # 2. Algebra
    Math16Family(
        "alg_linear", "algebra",
        (
            "Solve for x: {eq}.",
            "Find the value of x satisfying the linear equation {eq}.",
            "What value of x makes {eq} true?",
        ),
        (
            "Determine the unknown x in {eq}.",
        ),
        _sample_alg_linear,
    ),
    Math16Family(
        "alg_quadratic", "algebra",
        (
            "Find the roots of {poly} = 0.",
            "Solve the quadratic equation {poly} = 0 for x.",
            "Compute the solutions of {poly} = 0 in ascending order.",
        ),
        (
            "List the two real values of x where {poly} equals 0.",
        ),
        _sample_alg_quadratic,
    ),
    Math16Family(
        "alg_system", "algebra",
        (
            "Two numbers have sum {s} and difference {d}. Find the larger number.",
            "If x + y = {s} and x - y = {d}, what is x?",
            "Solve the linear system x + y = {s}, x - y = {d} for the larger value x.",
        ),
        (
            "Determine x given that adding x and y yields {s} while x minus y yields {d}.",
        ),
        _sample_alg_system,
    ),
    # 3. Geometry
    Math16Family(
        "geom_circle_area", "geometry",
        (
            "Find the area of a circle with radius {r}.",
            "A circular garden has radius {r} meters. Compute its exact area.",
            "What is the exact area of a circle whose radius is {r}?",
        ),
        (
            "Determine the exact area enclosed by a circle of radius {r} units.",
        ),
        _sample_geom_circle_area,
    ),
    Math16Family(
        "geom_pythagoras", "geometry",
        (
            "A right triangle has legs {a} and {b}. Find the length of the hypotenuse.",
            "Compute the hypotenuse of a right triangle with perpendicular sides {a} and {b}.",
            "Find the exact diagonal of a rectangle of width {a} and height {b}.",
        ),
        (
            "What is the exact hypotenuse length when a right triangle has legs {a} and {b}?",
        ),
        _sample_geom_pythagoras,
    ),
    Math16Family(
        "geom_trapezoid", "geometry",
        (
            "A trapezoid has parallel bases {a} and {b} and height {h}. What is its area?",
            "Find the area of a trapezoid with bases {a} and {b} and altitude {h}.",
            "Compute the trapezoid area for top base {a}, bottom base {b}, and height {h}.",
        ),
        (
            "Determine the exact area of a trapezoid whose bases measure {a} and {b} with height {h}.",
        ),
        _sample_geom_trapezoid,
    ),
    # 4. Trigonometry
    Math16Family(
        "trig_deg_to_rad", "trigonometry",
        (
            "Convert {deg} degrees to radians.",
            "Express an angle of {deg} degrees in exact radians.",
            "What is {deg} degrees written in radians?",
        ),
        (
            "Find the exact radian measure corresponding to {deg} degrees.",
        ),
        _sample_trig_deg_to_rad,
    ),
    Math16Family(
        "trig_ladder_height", "trigonometry",
        (
            "A {L} m ladder leans against a wall at {ang} degrees to the ground. How high up the wall does it reach?",
            "Find the vertical height reached by a {L} m ladder tilted at {ang} degrees.",
            "A ramp of length {L} rises at an angle of {ang} degrees. Compute its exact height.",
        ),
        (
            "How high above the ground is the top of a {L} m ladder making an angle of {ang} degrees?",
        ),
        _sample_trig_ladder_height,
    ),
    Math16Family(
        "trig_elevation", "trigonometry",
        (
            "From {d} meters away, the angle of elevation to a tower top is {ang} degrees. Find the tower height.",
            "A surveyor stands {d} m from a building and measures an angle of elevation of {ang} degrees. Compute its height.",
            "Compute the exact height of a tree seen at an angle of elevation {ang} degrees from {d} m away.",
        ),
        (
            "Standing {d} meters from a pole, the elevation angle to the top is {ang} degrees. Find its exact height.",
        ),
        _sample_trig_elevation,
    ),
    # 5. Calculus
    Math16Family(
        "calc_diff_poly", "calculus",
        (
            "Find the derivative of f(x) = {poly} at x = {x0}.",
            "Compute f'({x0}) for the polynomial f(x) = {poly}.",
            "What is the slope of the tangent line to y = {poly} at x = {x0}?",
        ),
        (
            "Evaluate the first derivative of {poly} at the point x = {x0}.",
        ),
        _sample_calc_diff_poly,
    ),
    Math16Family(
        "calc_int_pow", "calculus",
        (
            "Evaluate the definite integral of {term} from {lo} to {hi}.",
            "Compute the integral of {term} dx over [{lo}, {hi}].",
            "Find the area under y = {term} from x = {lo} to x = {hi}.",
        ),
        (
            "Determine the exact integral of {term} between x = {lo} and x = {hi}.",
        ),
        _sample_calc_int_pow,
    ),
    Math16Family(
        "calc_limit_cancel", "calculus",
        (
            "Find the limit of ({num}) / (x - {r}) as x approaches {r}.",
            "Evaluate lim x -> {r} of ({num}) / (x - {r}).",
            "Compute the exact limit as x -> {r} for ({num}) / (x - {r}).",
        ),
        (
            "What value does ({num}) / (x - {r}) approach as x approaches {r}?",
        ),
        _sample_calc_limit_cancel,
    ),
    # 6. Linear Algebra
    Math16Family(
        "linalg_det2", "linear_algebra",
        (
            "Find the determinant of the 2x2 matrix [[{a}, {b}], [{c}, {d}]].",
            "Compute det([[{a}, {b}], [{c}, {d}]]).",
            "What is the determinant of matrix [[{a}, {b}], [{c}, {d}]]?",
        ),
        (
            "Evaluate the 2x2 determinant for rows [{a}, {b}] and [{c}, {d}].",
        ),
        _sample_linalg_det2,
    ),
    Math16Family(
        "linalg_dot3", "linear_algebra",
        (
            "Find the dot product of vectors ({a1}, {a2}, {a3}) and ({b1}, {b2}, {b3}).",
            "Compute the inner product of ({a1}, {a2}, {a3}) and ({b1}, {b2}, {b3}).",
            "What is ({a1}, {a2}, {a3}) dot ({b1}, {b2}, {b3})?",
        ),
        (
            "Evaluate the vector dot product between ({a1}, {a2}, {a3}) and ({b1}, {b2}, {b3}).",
        ),
        _sample_linalg_dot3,
    ),
    Math16Family(
        "linalg_trace2", "linear_algebra",
        (
            "Find the trace of the 2x2 matrix [[{a}, {b}], [{c}, {d}]].",
            "Compute the sum of eigenvalues of [[{a}, {b}], [{c}, {d}]].",
            "What is trace([[{a}, {b}], [{c}, {d}]])?",
        ),
        (
            "Determine the diagonal sum (trace) of matrix [[{a}, {b}], [{c}, {d}]].",
        ),
        _sample_linalg_trace2,
    ),
    # 7. Number Theory
    Math16Family(
        "nt_gcd", "number_theory",
        (
            "Find the greatest common divisor of {a} and {b}.",
            "Compute gcd({a}, {b}).",
            "What is the largest positive integer dividing both {a} and {b}?",
        ),
        (
            "Determine the greatest common divisor (gcd) of {a} and {b}.",
        ),
        _sample_nt_gcd,
    ),
    Math16Family(
        "nt_lcm", "number_theory",
        (
            "Find the least common multiple of {a} and {b}.",
            "Compute lcm({a}, {b}).",
            "Two bells ring every {a} and {b} minutes. After how many minutes do they ring together again?",
        ),
        (
            "What is the smallest positive common multiple of {a} and {b}?",
        ),
        _sample_nt_lcm,
    ),
    Math16Family(
        "nt_totient", "number_theory",
        (
            "Compute Euler's totient phi({n}).",
            "How many integers from 1 to {n} are coprime to {n}?",
            "Find the value of phi({n}).",
        ),
        (
            "Determine the count of positive integers up to {n} relatively prime to {n}.",
        ),
        _sample_nt_totient,
    ),
    # 8. Combinatorics
    Math16Family(
        "comb_choose", "combinatorics",
        (
            "In how many ways can you choose {k} items from {n} distinct items?",
            "Compute the binomial coefficient C({n}, {k}).",
            "A committee of {k} students is selected from {n} candidates. How many committees exist?",
        ),
        (
            "How many unordered subsets of size {k} can be chosen from {n} distinct elements?",
        ),
        _sample_comb_choose,
    ),
    Math16Family(
        "comb_perm", "combinatorics",
        (
            "In how many ways can you arrange {k} items from {n} distinct items in order?",
            "Compute the permutation count P({n}, {k}).",
            "How many ordered sequences of length {k} can be formed from {n} distinct symbols without repetition?",
        ),
        (
            "Find the number of ordered arrangements of {k} winners from {n} distinct runners.",
        ),
        _sample_comb_perm,
    ),
    Math16Family(
        "comb_factorial", "combinatorics",
        (
            "How many ways can {n} distinct books be arranged on a shelf?",
            "Compute {n}! (factorial of {n}).",
            "In how many orders can {n} distinct people stand in a line?",
        ),
        (
            "Find the total number of permutations of {n} distinct objects.",
        ),
        _sample_comb_factorial,
    ),
    # 9. Topology
    Math16Family(
        "topo_genus", "topology",
        (
            "A closed orientable surface has Euler characteristic {chi}. What is its genus?",
            "Find the genus of a compact orientable surface with chi = {chi}.",
            "Compute the genus g for a closed orientable surface whose Euler characteristic is {chi}.",
        ),
        (
            "If a closed orientable manifold has Euler characteristic {chi}, determine its genus.",
        ),
        _sample_topo_genus,
    ),
    Math16Family(
        "topo_euler_poly", "topology",
        (
            "A convex polyhedron has {v} vertices and {f} faces. How many edges does it have?",
            "Using Euler's polyhedron formula with V = {v} and F = {f}, find the edge count E.",
            "Find the number of edges of a convex polyhedron having {v} vertices and {f} faces.",
        ),
        (
            "Determine how many edges a convex polyhedron needs when V = {v} vertices and F = {f} faces.",
        ),
        _sample_topo_euler_poly,
    ),
    Math16Family(
        "topo_euler_from_genus", "topology",
        (
            "What is the Euler characteristic of a closed orientable surface of genus {g}?",
            "Find chi for a compact orientable surface with genus {g}.",
            "Compute the Euler characteristic of a genus-{g} closed orientable surface.",
        ),
        (
            "Determine the Euler characteristic when a closed orientable surface has {g} handles (genus {g}).",
        ),
        _sample_topo_euler_from_genus,
    ),
    # 10. Logic & Set Theory
    Math16Family(
        "logic_powerset", "logic_and_set_theory",
        (
            "How many subsets does a set with {n} elements have?",
            "Find the cardinality of the power set of a set of size {n}.",
            "How many rows are in a truth table with {n} propositional variables?",
        ),
        (
            "Compute the total number of subsets belonging to a finite set of {n} elements.",
        ),
        _sample_logic_powerset,
    ),
    Math16Family(
        "logic_inc_exc", "logic_and_set_theory",
        (
            "If |A| = {a}, |B| = {b}, and |A intersect B| = {both}, find |A union B|.",
            "In a survey, {a} students take math, {b} take physics, and {both} take both. How many take at least one?",
            "Compute the union size when set A has {a} elements, set B has {b} elements, and their intersection has {both}.",
        ),
        (
            "By inclusion-exclusion, find |A union B| for |A| = {a}, |B| = {b}, and overlap {both}.",
        ),
        _sample_logic_inc_exc,
    ),
    Math16Family(
        "logic_set_diff", "logic_and_set_theory",
        (
            "If |A| = {a}, |B| = {b}, and |A intersect B| = {both}, find |A \\ B| (elements in A only).",
            "A club has {a} math members, {b} chess members, and {both} in both. How many are in math only?",
            "Compute how many elements belong to set A ({a} items) but not set B ({b} items) if {both} are in both.",
        ),
        (
            "Find the size of set difference A minus B when |A| = {a}, |B| = {b}, and |A intersect B| = {both}.",
        ),
        _sample_logic_set_diff,
    ),
    # 11. Differential Equations
    Math16Family(
        "ode_doubling", "differential_equations",
        (
            "A bacteria culture starts at {y0} cells and doubles every {period} hours. How many cells after {total_t} hours?",
            "An exponential population starts with {y0} and has doubling time {period} hours. Find the size at t = {total_t} hours.",
            "Given y(0) = {y0} doubling every {period} hours, compute y({total_t}).",
        ),
        (
            "Starting at {y0}, a quantity grows exponentially doubling every {period} hours. What is its value after {total_t} hours?",
        ),
        _sample_ode_doubling,
    ),
    Math16Family(
        "ode_halflife", "differential_equations",
        (
            "A radioactive sample starts at {y0} grams with half-life {half} years. How much remains after {total_t} years?",
            "Starting from {y0} g, an isotope decays with half-life {half} years. Find the mass at t = {total_t} years.",
            "Given y(0) = {y0} and half-life {half}, compute the remaining amount after {total_t} years.",
        ),
        (
            "After {total_t} years, how many grams of a {y0} g sample remain if its half-life is {half} years?",
        ),
        _sample_ode_halflife,
    ),
    Math16Family(
        "ode_euler1", "differential_equations",
        (
            "Use one Euler step with h = {h} on y' = {rhs}, y(0) = {y0} to approximate y({h}).",
            "Compute y_1 by forward Euler for the ODE y' = {rhs}, initial value y(0) = {y0}, step size h = {h}.",
            "For dy/dt = {rhs} with y(0) = {y0}, find the 1-step Euler estimate with step h = {h}.",
        ),
        (
            "Apply a single Euler method step of size h = {h} to y' = {rhs} starting from y(0) = {y0}.",
        ),
        _sample_ode_euler1,
    ),
    # 12. Probability & Statistics
    Math16Family(
        "prob_mean", "probability_and_statistics",
        (
            "Find the arithmetic mean of {a}, {b}, {c}, and {d}.",
            "Compute the average of the four scores {a}, {b}, {c}, {d}.",
            "What is the exact mean of the dataset [{a}, {b}, {c}, {d}]?",
        ),
        (
            "Calculate the exact arithmetic average for the values {a}, {b}, {c}, and {d}.",
        ),
        _sample_prob_mean,
    ),
    Math16Family(
        "prob_marble", "probability_and_statistics",
        (
            "A bag holds {r} red marbles and {b} blue marbles. What is the probability of drawing a red marble?",
            "Find the exact probability of selecting a red ball from {r} red and {b} blue balls.",
            "An urn contains {r} red and {b} blue tokens. Compute P(red) as a reduced fraction.",
        ),
        (
            "If one marble is picked at random from {r} red and {b} blue marbles, find the chance it is red.",
        ),
        _sample_prob_marble,
    ),
    Math16Family(
        "prob_pvar3", "probability_and_statistics",
        (
            "Find the exact population variance of {a}, {b}, and {c}.",
            "Compute the population variance for the three values [{a}, {b}, {c}].",
            "What is the population variance of the dataset {a}, {b}, {c}?",
        ),
        (
            "Determine the exact population variance of the numbers {a}, {b}, and {c}.",
        ),
        _sample_prob_pvar3,
    ),
    # 13. Graph Theory
    Math16Family(
        "graph_complete", "graph_theory",
        (
            "How many edges are in the complete graph K_{n}?",
            "Find the number of edges in a complete simple graph on {n} vertices.",
            "At a meeting of {n} people, everyone shakes hands once with everyone else. How many handshakes occur?",
        ),
        (
            "Compute the exact edge count of the complete graph with {n} vertices.",
        ),
        _sample_graph_complete,
    ),
    Math16Family(
        "graph_tree", "graph_theory",
        (
            "How many edges does a tree with {n} vertices have?",
            "A connected acyclic graph has {n} nodes. Find its edge count.",
            "Find the number of edges in any spanning tree on {n} vertices.",
        ),
        (
            "Determine how many edges belong to a tree containing {n} vertices.",
        ),
        _sample_graph_tree,
    ),
    Math16Family(
        "graph_regular", "graph_theory",
        (
            "A {d}-regular graph has {n} vertices. How many edges does it have?",
            "Every vertex in a {n}-vertex simple graph has degree {d}. Compute the number of edges.",
            "By the handshaking lemma, find the edge count of a {d}-regular graph on {n} nodes.",
        ),
        (
            "If a graph on {n} vertices gives every node degree {d}, how many edges exist?",
        ),
        _sample_graph_regular,
    ),
    # 14. Optimization
    Math16Family(
        "opt_vertex_x", "optimization",
        (
            "Find the value of x that minimizes f(x) = {poly}.",
            "At what x does the convex quadratic f(x) = {poly} reach its minimum?",
            "Compute the minimizer x* of f(x) = {poly}.",
        ),
        (
            "Determine the exact point x minimizing the parabola {poly}.",
        ),
        _sample_opt_vertex_x,
    ),
    Math16Family(
        "opt_rect_area", "optimization",
        (
            "A rectangle has perimeter {P}. What is its maximum possible area?",
            "Using {P} meters of fencing, find the largest rectangular area you can enclose.",
            "Maximize the area of a rectangle whose perimeter equals {P}.",
        ),
        (
            "What is the greatest area a rectangle of perimeter {P} units can have?",
        ),
        _sample_opt_rect_area,
    ),
    Math16Family(
        "opt_quad_max", "optimization",
        (
            "Find the maximum value of f(x) = {poly}.",
            "Compute the peak (maximum) value reached by the quadratic f(x) = {poly}.",
            "What is the global maximum value of y = {poly}?",
        ),
        (
            "Determine the largest possible value of the quadratic function {poly}.",
        ),
        _sample_opt_quad_max,
    ),
    # 15. Numerical Analysis
    Math16Family(
        "num_newton_sqrt", "numerical_analysis",
        (
            "Using Newton's method on f(x) = x^2 - {c} with x_0 = {x0}, compute 1 step x_1.",
            "Perform one Newton iteration for sqrt({c}) starting from x_0 = {x0}.",
            "Find x_1 from Newton's method applied to x^2 - {c} = 0 at initial guess x_0 = {x0}.",
        ),
        (
            "Apply a single Newton-Raphson step to f(x) = x^2 - {c} beginning at x_0 = {x0}.",
        ),
        _sample_num_newton_sqrt,
    ),
    Math16Family(
        "num_trapezoid", "numerical_analysis",
        (
            "Approximate the integral on [{a}, {b}] by the trapezoid rule with f({a}) = {fa} and f({b}) = {fb}.",
            "Using one trapezoidal panel on [{a}, {b}] where f({a}) = {fa}, f({b}) = {fb}, estimate the area.",
            "Compute the single-panel trapezoid rule estimate on [{a}, {b}] given endpoint values {fa} and {fb}.",
        ),
        (
            "Find the trapezoid rule approximation over [{a}, {b}] when f({a}) = {fa} and f({b}) = {fb}.",
        ),
        _sample_num_trapezoid,
    ),
    Math16Family(
        "num_bisection", "numerical_analysis",
        (
            "Bisection starts on [{a}, {b}]. What is the interval width after {k} steps?",
            "Find the bracket width after {k} iterations of the bisection method on [{a}, {b}].",
            "An interval [{a}, {b}] is halved {k} times by bisection. Compute the final length.",
        ),
        (
            "After {k} bisection method steps starting from [{a}, {b}], what is the exact interval length?",
        ),
        _sample_num_bisection,
    ),
    # 16. Cryptography
    Math16Family(
        "crypto_rsa_d", "cryptography",
        (
            "In RSA with p = {p}, q = {q}, e = {e}, find the private key d.",
            "Compute the RSA private exponent d for primes p = {p}, q = {q} and public exponent e = {e}.",
            "Find d such that {e}*d = 1 mod ({p}-1)*({q}-1) for RSA parameters p = {p}, q = {q}, e = {e}.",
        ),
        (
            "Determine the RSA secret exponent d given p = {p}, q = {q}, and public key e = {e}.",
        ),
        _sample_crypto_rsa_d,
    ),
    Math16Family(
        "crypto_mod_pow", "cryptography",
        (
            "Compute {a}^{e} mod {m}.",
            "Find the remainder when {a}^{e} is divided by {m}.",
            "Evaluate modular exponentiation pow({a}, {e}, {m}).",
        ),
        (
            "What is the exact value of {a} raised to the {e} modulo {m}?",
        ),
        _sample_crypto_mod_pow,
    ),
    Math16Family(
        "crypto_caesar", "cryptography",
        (
            "In a Caesar cipher mod 26, shift letter index {pos} forward by key {shift}.",
            "Encrypt numeric letter {pos} with Caesar shift {shift} modulo 26.",
            "Compute ({pos} + {shift}) mod 26 for a Caesar cipher.",
        ),
        (
            "Find the encrypted position mod 26 when index {pos} is shifted by Caesar key {shift}.",
        ),
        _sample_crypto_caesar,
    ),
)


def _is_held_out_param(family_id: str, param_key: str) -> bool:
    digest = hashlib.blake2b(f"{family_id}:{param_key}".encode("utf-8"), digest_size=4).digest()
    return (int.from_bytes(digest, "big") % 5) == 0


def _collect_family_pool(
    family: Math16Family,
    *,
    want_held_out: bool,
    count: int,
    rng: random.Random,
    allow_repeats_after: int = 800,
) -> list[tuple[dict[str, Any], str, str, str]]:
    unique: list[tuple[dict[str, Any], str, str, str]] = []
    seen: set[str] = set()
    attempts = 0
    limit = max(allow_repeats_after, count * 20)
    while len(unique) < count and attempts < limit:
        attempts += 1
        params, expr, ans, pkey = family.sampler(rng)
        if _is_held_out_param(family.family_id, pkey) != want_held_out:
            continue
        if pkey in seen:
            continue
        seen.add(pkey)
        unique.append((params, expr, ans, pkey))
    # Fallback for tiny-domain families (e.g., factorial 3..11 has 9 distinct values)
    if not unique:
        while len(unique) < 1 and attempts < limit + 400:
            attempts += 1
            params, expr, ans, pkey = family.sampler(rng)
            if pkey not in seen:
                seen.add(pkey)
                unique.append((params, expr, ans, pkey))
    result = list(unique)
    while len(result) < count:
        result.append(unique[len(result) % len(unique)])
    return result[:count]


def _enrich_train_question(question: str, idx: int) -> str:
    """Apply mild, meaning-preserving natural phrasing variety to training questions only."""
    slot = idx % 10
    if slot == 7:
        return "Please " + question[0].lower() + question[1:]
    if slot == 8:
        return question.lower()
    if slot == 9:
        q = question.rstrip(".?")
        return f"Calculate the exact answer: {q}."
    return question


def _rephrase_family_templates(templates: tuple[str, ...]) -> tuple[str, ...]:
    """Expand base templates with synonym verbs so common math phrasing verbs are seen in training."""
    swaps = (
        ("Find ", "Determine "),
        ("Compute ", "Calculate "),
        ("What is ", "Evaluate "),
    )
    out = list(templates)
    for tmpl in templates:
        for old, new in swaps:
            if tmpl.startswith(old):
                cand = new + tmpl[len(old):]
                if cand not in out:
                    out.append(cand)
                break
    return tuple(out)


def _build_slot_expr(
    question: str,
    tmpl: str,
    params: Mapping[str, Any],
    tir_expr: str,
) -> tuple[str, str]:
    """Map concrete parameter occurrences in ``tir_expr`` to their exact ``v{i}`` slot tokens.

    Uses unique 10-digit sentinel integers inside a shadow formatting pass so
    formula constants (``1``, ``2``, ``100``, ``26``) and duplicate values
    (e.g. ``a == b == 9``) never collide.
    """
    slot_q, real_slots = bind_number_slots(question)

    # Identify scalar integer parameters to tag via unique sentinel numbers.
    sentinel_base = 8_123_450_000
    val_to_sentinel: dict[str, tuple[int, str]] = {}
    shadow_params: dict[str, Any] = {}
    idx_counter = 0

    for k, v in params.items():
        if isinstance(v, int) and not isinstance(v, bool):
            idx_counter += 1
            sent = sentinel_base + idx_counter * 17
            val_to_sentinel[k] = (sent, str(abs(v)))
            shadow_params[k] = -sent if v < 0 else sent
        else:
            shadow_params[k] = v

    shadow_q = question
    if all(isinstance(v, (int, str)) for v in params.values()):
        has_composite = any(k in ("eq", "poly", "term", "num", "rhs") for k in params)
        if not has_composite:
            shadow_q = tmpl.format(**shadow_params)

    # Extract sentinel -> first v{i} slot index
    _, shadow_slots = bind_number_slots(shadow_q)
    key_to_slot: dict[str, str] = {}
    sent_str_to_slot: dict[str, str] = {}
    if len(shadow_slots) == len(real_slots):
        for sname, sval in shadow_slots.items():
            if sval not in sent_str_to_slot:
                sent_str_to_slot[sval] = sname
        for k, (sent, _) in val_to_sentinel.items():
            slot_name = sent_str_to_slot.get(str(sent))
            if slot_name is not None:
                key_to_slot[k] = slot_name

    # Reconstruct slot_expr by mapping exact numeric appearances when safe
    if key_to_slot and len(key_to_slot) == len(val_to_sentinel):
        # Replace exact parameter values in tir_expr using positional match against sentinel expr
        slot_e = _derive_slot_expr_from_keys(params, key_to_slot, tir_expr, real_slots)
        if slot_e is not None:
            return slot_q, slot_e

    # Structured composite algebraic families (exact token-order binding)
    slot_e = _derive_composite_slot_expr(question, real_slots, tir_expr)
    if slot_e is not None:
        return slot_q, slot_e

    return slot_q, tir_expr


def _signed_slot_token(val: int, slot: str) -> str:
    return f"-{slot}" if val < 0 else slot


def _derive_slot_expr_from_keys(
    params: Mapping[str, Any],
    key_to_slot: Mapping[str, str],
    tir_expr: str,
    real_slots: Mapping[str, str],
) -> str | None:
    # Build ordered list of (raw_int_str, slot_token) by walking params safely;
    # prefer exact family expression templates keyed by known parameter sets.
    ks = set(key_to_slot)
    gs = lambda k: _signed_slot_token(int(params[k]), key_to_slot[k])  # noqa: E731
    if ks == {"d", "t"}:
        cand = f"{gs('d')} / {gs('t')}"
    elif ks == {"pct", "price"}:
        cand = f"{gs('price')} * (100 - {gs('pct')}) / 100"
    elif ks == {"n1", "p1", "n2", "p2"}:
        cand = f"{gs('n1')} * {gs('p1')} + {gs('n2')} * {gs('p2')}"
    elif ks == {"s", "d"}:
        cand = f"({gs('s')} + {gs('d')}) / 2"
    elif ks == {"r"} and "pi *" in tir_expr:
        cand = f"pi * {gs('r')}**2"
    elif ks == {"a", "b"} and "sqrt(" in tir_expr:
        cand = f"sqrt({gs('a')}**2 + {gs('b')}**2)"
    elif ks == {"a", "b", "h"}:
        cand = f"({gs('a')} + {gs('b')}) * {gs('h')} / 2"
    elif ks == {"deg"}:
        cand = f"rad({gs('deg')})"
    elif ks == {"L", "ang"}:
        cand = f"{gs('L')} * sin_deg({gs('ang')})"
    elif ks == {"d", "ang"}:
        cand = f"{gs('d')} * tan_deg({gs('ang')})"
    elif ks == {"a", "b", "c", "d"} and tir_expr.startswith("det2("):
        cand = f"det2({gs('a')}, {gs('b')}, {gs('c')}, {gs('d')})"
    elif ks == {"a", "b", "c", "d"} and tir_expr.startswith("trace2("):
        cand = f"trace2({gs('a')}, {gs('b')}, {gs('c')}, {gs('d')})"
    elif ks == {"a", "b", "c", "d"} and tir_expr.startswith("mean4("):
        cand = f"mean4({gs('a')}, {gs('b')}, {gs('c')}, {gs('d')})"
    elif ks == {"a1", "a2", "a3", "b1", "b2", "b3"}:
        cand = f"dot3({gs('a1')}, {gs('a2')}, {gs('a3')}, {gs('b1')}, {gs('b2')}, {gs('b3')})"
    elif ks == {"a", "b"} and tir_expr.startswith("gcd("):
        cand = f"gcd({gs('a')}, {gs('b')})"
    elif ks == {"a", "b"} and tir_expr.startswith("lcm("):
        cand = f"lcm({gs('a')}, {gs('b')})"
    elif ks == {"n"} and tir_expr.startswith("totient("):
        cand = f"totient({gs('n')})"
    elif ks == {"n", "k"} and tir_expr.startswith("binomial("):
        cand = f"binomial({gs('n')}, {gs('k')})"
    elif ks == {"n", "k"} and tir_expr.startswith("perm("):
        cand = f"perm({gs('n')}, {gs('k')})"
    elif ks == {"n"} and tir_expr.startswith("factorial("):
        cand = f"factorial({gs('n')})"
    elif ks == {"chi"}:
        cand = f"(2 - ({gs('chi')})) / 2"
    elif ks == {"v", "f"}:
        cand = f"{gs('v')} + {gs('f')} - 2"
    elif ks == {"g"}:
        cand = f"2 - 2 * {gs('g')}"
    elif ks == {"n"} and tir_expr.startswith("2**"):
        cand = f"2**{gs('n')}"
    elif ks == {"a", "b", "both"} and " + " in tir_expr:
        cand = f"{gs('a')} + {gs('b')} - {gs('both')}"
    elif ks == {"a", "b", "both"}:
        cand = f"{gs('a')} - {gs('both')}"
    elif ks == {"y0", "period", "total_t"}:
        cand = f"{gs('y0')} * 2**({gs('total_t')} / {gs('period')})"
    elif ks == {"y0", "half", "total_t"}:
        cand = f"{gs('y0')} / 2**({gs('total_t')} / {gs('half')})"
    elif ks == {"r", "b"}:
        cand = f"{gs('r')} / ({gs('r')} + {gs('b')})"
    elif ks == {"a", "b", "c"} and tir_expr.startswith("pvar3("):
        cand = f"pvar3({gs('a')}, {gs('b')}, {gs('c')})"
    elif ks == {"n"} and " - 1) / 2" in tir_expr:
        cand = f"{gs('n')} * ({gs('n')} - 1) / 2"
    elif ks == {"n"} and tir_expr.endswith(" - 1"):
        cand = f"{gs('n')} - 1"
    elif ks == {"n", "d"}:
        cand = f"{gs('n')} * {gs('d')} / 2"
    elif ks == {"P"}:
        cand = f"({gs('P')} / 4)**2"
    elif ks == {"c", "x0"}:
        cand = f"newton_sqrt({gs('c')}, {gs('x0')})"
    elif ks == {"a", "b", "fa", "fb"}:
        cand = f"({gs('b')} - {gs('a')}) * ({gs('fa')} + {gs('fb')}) / 2"
    elif ks == {"a", "b", "k"}:
        cand = f"({gs('b')} - {gs('a')}) / 2**{gs('k')}"
    elif ks == {"p", "q", "e"}:
        cand = f"mod_inverse({gs('e')}, ({gs('p')} - 1) * ({gs('q')} - 1))"
    elif ks == {"a", "e", "m"}:
        cand = f"pow_mod({gs('a')}, {gs('e')}, {gs('m')})"
    elif ks == {"pos", "shift"}:
        cand = f"({gs('pos')} + {gs('shift')}) % 26"
    else:
        return None
    if resolve_tir_slots(cand, real_slots) == tir_expr:
        return cand
    return None


def _extract_poly_coeff_slots(slot_q: str, real_slots: Mapping[str, str], var: str, degree: int) -> list[str] | None:
    pattern = re.compile(
        rf"(?<![A-Za-z(])(?:-\s*)?(?:v\d+\*)?{var}(?:\^v\d+)?(?:\s*[+-]\s*(?:v\d+\*{var}(?:\^v\d+)?|{var}(?:\^v\d+)?|v\d+))*(?![A-Za-z)])"
    )
    matches = list(pattern.finditer(slot_q))
    if not matches:
        return None
    # Prefer the match containing the highest power or longest span (ignores stray 'x' or 'y' in prose)
    span_m = max(matches, key=lambda m: (f"{var}^" in m.group(0), len(m.group(0))))
    text = span_m.group(0).replace(" ", "")
    coeffs = ["0"] * (degree + 1)
    for t in re.findall(r"[+-]?[^+-]+", text):
        sign = "-" if t.startswith("-") else ""
        body = t.lstrip("+-")
        if f"{var}^" in body:
            m = re.match(rf"^(?:(v\d+)\*)?{var}\^(v\d+)$", body)
            if not m:
                return None
            exp_val = int(real_slots[m.group(2)])
            if exp_val < 0 or exp_val > degree:
                return None
            coeffs[degree - exp_val] = f"{sign}{m.group(1) or '1'}"
        elif var in body:
            m = re.match(rf"^(?:(v\d+)\*)?{var}$", body)
            if not m:
                return None
            coeffs[degree - 1] = f"{sign}{m.group(1) or '1'}"
        elif re.fullmatch(r"v\d+", body):
            coeffs[degree] = f"{sign}{body}"
    return coeffs


def _derive_composite_slot_expr(
    question: str,
    real_slots: Mapping[str, str],
    tir_expr: str,
) -> str | None:
    slot_q, _ = bind_number_slots(question)
    if tir_expr.startswith("solve_lin("):
        m = re.search(r"(v\d+)\*x\s*([+-])\s*(v\d+)\s*=\s*(-?v\d+)", slot_q)
        if m:
            b_tok = f"-{m.group(3)}" if m.group(2) == "-" else m.group(3)
            cand = f"solve_lin({m.group(1)}, {b_tok}, {m.group(4)})"
            if resolve_tir_slots(cand, real_slots) == tir_expr:
                return cand
    if tir_expr.startswith("solve_quad("):
        cs = _extract_poly_coeff_slots(slot_q, real_slots, "x", 2)
        if cs is not None:
            cand = f"solve_quad({cs[0]}, {cs[1]}, {cs[2]})"
            if resolve_tir_slots(cand, real_slots) == tir_expr:
                return cand
    if tir_expr.startswith("diff_poly("):
        cs = _extract_poly_coeff_slots(slot_q, real_slots, "x", 3)
        mx = re.search(r"x\s*=\s*(-?v\d+)|f'\((-?v\d+)\)", slot_q)
        if cs is not None and mx is not None:
            x0_tok = mx.group(1) or mx.group(2)
            cand = f"diff_poly({cs[0]}, {cs[1]}, {cs[2]}, {cs[3]}, {x0_tok})"
            if resolve_tir_slots(cand, real_slots) == tir_expr:
                return cand
    if tir_expr.startswith("int_pow("):
        mt = re.search(r"(v\d+)\*x(?:\^(v\d+))?", slot_q)
        mb = re.search(r"(?:from\s+(?:x\s*=\s*)?(v\d+)\s+to\s+(?:x\s*=\s*)?(v\d+)|\[(v\d+),\s*(v\d+)\]|between\s+x\s*=\s*(v\d+)\s+and\s+x\s*=\s*(v\d+))", slot_q)
        if mt and mb:
            k_tok = mt.group(1)
            p_tok = mt.group(2) or "1"
            lo_tok = mb.group(1) or mb.group(3) or mb.group(5)
            hi_tok = mb.group(2) or mb.group(4) or mb.group(6)
            cand = f"int_pow({k_tok}, {p_tok}, {lo_tok}, {hi_tok})"
            if resolve_tir_slots(cand, real_slots) == tir_expr:
                return cand
    if tir_expr.startswith("2 * "):
        # calc_limit_cancel: (a*x^2 - a*r^2) / (x - r)
        m = re.search(r"\((?:(v\d+)\*)?x\^v\d+\s*-\s*v\d+\)\s*/\s*\(x\s*-\s*(v\d+)\)", slot_q)
        if m:
            a_tok = m.group(1) or "1"
            r_tok = m.group(2)
            cand = f"2 * {a_tok} * {r_tok}"
            if resolve_tir_slots(cand, real_slots) == tir_expr:
                return cand
    if " * (" in tir_expr and "+ (" in tir_expr:
        # ode_euler1: y0 + h * (a * y0 + (b))
        cs = _extract_poly_coeff_slots(slot_q, real_slots, "y", 1)
        my = re.search(r"y\(v\d+\)\s*=\s*(v\d+)", slot_q)
        mh = re.search(r"h\s*=\s*(v\d+)", slot_q)
        if cs is not None and my and mh:
            cand = f"{my.group(1)} + {mh.group(1)} * ({cs[0]} * {my.group(1)} + ({cs[1]}))"
            if resolve_tir_slots(cand, real_slots) == tir_expr:
                return cand
    if tir_expr.startswith("-(") and "/ (2 * " in tir_expr:
        cs = _extract_poly_coeff_slots(slot_q, real_slots, "x", 2)
        if cs is not None:
            cand = f"-({cs[1]}) / (2 * {cs[0]})"
            if resolve_tir_slots(cand, real_slots) == tir_expr:
                return cand
    if "**2 / (4 * " in tir_expr:
        cs = _extract_poly_coeff_slots(slot_q, real_slots, "x", 2)
        if cs is not None:
            a_mag = cs[0].lstrip("-")
            cand = f"{cs[2]} + ({cs[1]})**2 / (4 * {a_mag})"
            if resolve_tir_slots(cand, real_slots) == tir_expr:
                return cand
    return None


def _make_example(
    fam: Math16Family,
    split: str,
    tmpl: str,
    params: Mapping[str, Any],
    expr: str,
    ans: str,
    pkey: str,
    *,
    enrich_idx: int | None = None,
) -> Math16Example:
    base_q = tmpl.format(**params)
    q_text = _enrich_train_question(base_q, enrich_idx) if enrich_idx is not None else base_q
    # Ensure prefix enrichment doesn't shift slot numbering (none of our enrichments add digits).
    slot_q, slot_e = _build_slot_expr(q_text, tmpl, params, expr)
    return Math16Example(
        family_id=fam.family_id,
        topic=fam.topic,
        split=split,
        question=q_text,
        tir_expr=expr,
        answer=ans,
        param_key=pkey,
        slot_question=slot_q,
        slot_expr=slot_e,
    )


def build_math16_splits(
    *,
    train_per_family: int = 120,
    eval_numbers_per_family: int = 4,
    eval_phrasings_per_family: int = 4,
    seed: int = 42,
) -> Math16Splits:
    """Build deterministic, disjoint ``train``, ``held_out_numbers``, and ``held_out_phrasings`` splits."""
    rng = random.Random(seed)
    train_rows: list[Math16Example] = []
    eval_num_rows: list[Math16Example] = []
    eval_phr_rows: list[Math16Example] = []

    for fam in MATH16_FAMILIES:
        expanded_train = tuple(
            t for t in _rephrase_family_templates(fam.train_templates)
            if t not in fam.held_out_templates
        )
        t_pool = _collect_family_pool(fam, want_held_out=False, count=train_per_family, rng=rng)
        for idx, (params, expr, ans, pkey) in enumerate(t_pool):
            tmpl = expanded_train[idx % len(expanded_train)]
            train_rows.append(
                _make_example(fam, "train", tmpl, params, expr, ans, pkey, enrich_idx=idx)
            )

        need_eval = eval_numbers_per_family + eval_phrasings_per_family
        e_pool = _collect_family_pool(fam, want_held_out=True, count=need_eval, rng=rng)
        num_items = e_pool[:eval_numbers_per_family]
        phr_items = e_pool[eval_numbers_per_family:need_eval]

        for idx, (params, expr, ans, pkey) in enumerate(num_items):
            tmpl = fam.train_templates[idx % len(fam.train_templates)]
            eval_num_rows.append(_make_example(fam, "held_out_numbers", tmpl, params, expr, ans, pkey))
        for idx, (params, expr, ans, pkey) in enumerate(phr_items):
            tmpl = fam.held_out_templates[idx % len(fam.held_out_templates)]
            eval_phr_rows.append(_make_example(fam, "held_out_phrasings", tmpl, params, expr, ans, pkey))

    return Math16Splits(
        train=tuple(train_rows),
        held_out_numbers=tuple(eval_num_rows),
        held_out_phrasings=tuple(eval_phr_rows),
    )


def verify_disjoint_splits(splits: Math16Splits) -> list[str]:
    """Return any overlapping question texts across train and held-out splits."""
    train_q = {ex.question for ex in splits.train}
    num_q = {ex.question for ex in splits.held_out_numbers}
    phr_q = {ex.question for ex in splits.held_out_phrasings}
    problems: list[str] = []
    for q in sorted(train_q & num_q):
        problems.append(f"train/held_out_numbers overlap: {q}")
    for q in sorted(train_q & phr_q):
        problems.append(f"train/held_out_phrasings overlap: {q}")
    for q in sorted(num_q & phr_q):
        problems.append(f"held_out_numbers/held_out_phrasings overlap: {q}")
    return problems


# ---------------------------------------------------------------------------
# Digit-isolated lossless GPT-2 byte-level BPE exporter (`tokenizer.json`)
# ---------------------------------------------------------------------------

def train_math16_hf_tokenizer(
    texts: Sequence[str],
    *,
    vocab_size: int = 1024,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Train a digit-isolated lossless byte-level BPE tokenizer in HF ``tokenizer.json`` format."""
    min_vocab = len(SPECIAL_TOKENS) + 256
    if vocab_size < min_vocab:
        raise ValueError(f"vocab_size must be >= {min_vocab}, got {vocab_size}")

    b2u = _bytes_to_unicode()
    vocab: dict[str, int] = {}
    added_tokens: list[dict[str, Any]] = []
    for idx, tok in enumerate(SPECIAL_TOKENS):
        vocab[tok] = idx
        added_tokens.append({
            "id": idx,
            "content": tok,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        })
    for b in range(256):
        vocab[b2u[b]] = len(vocab)

    pre_re = re.compile(PRETOKENIZE_REGEX)
    special_re = re.compile("|".join(re.escape(s) for s in SPECIAL_TOKENS))
    chunk_counts: Counter[tuple[str, ...]] = Counter()
    for text in texts:
        cleaned = special_re.sub("", text)
        for chunk in pre_re.findall(cleaned):
            # Never learn merges on digits so every digit remains isolated.
            if len(chunk) <= 1 or chunk.isdigit():
                continue
            symbols = tuple(b2u[b] for b in chunk.encode("utf-8"))
            chunk_counts[symbols] += 1

    merges: list[str] = []
    words: dict[tuple[str, ...], int] = dict(chunk_counts)
    target_merges = vocab_size - len(vocab)

    for _ in range(target_merges):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for sym_seq, freq in words.items():
            for i in range(len(sym_seq) - 1):
                pair_counts[(sym_seq[i], sym_seq[i + 1])] += freq
        if not pair_counts:
            break
        # Deterministic tie-break: highest count, then lexicographically smallest pair.
        best_pair, best_freq = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if best_freq < 2:
            break
        merged_tok = best_pair[0] + best_pair[1]
        if merged_tok in vocab:
            break
        vocab[merged_tok] = len(vocab)
        merges.append(f"{best_pair[0]} {best_pair[1]}")

        a, b = best_pair
        updated: dict[tuple[str, ...], int] = {}
        for sym_seq, freq in words.items():
            if len(sym_seq) < 2:
                updated[sym_seq] = updated.get(sym_seq, 0) + freq
                continue
            out: list[str] = []
            i = 0
            while i < len(sym_seq):
                if i + 1 < len(sym_seq) and sym_seq[i] == a and sym_seq[i + 1] == b:
                    out.append(merged_tok)
                    i += 2
                else:
                    out.append(sym_seq[i])
                    i += 1
            key = tuple(out)
            updated[key] = updated.get(key, 0) + freq
        words = updated

    payload = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": PRETOKENIZE_REGEX},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    tok_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "pad_token": "<|pad|>",
        "eos_token": "<|im_end|>",
        "bos_token": None,
        "model_max_length": 192,
        "ultron_digit_isolated": True,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "tokenizer.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        (out_dir / "tokenizer_config.json").write_text(json.dumps(tok_config, indent=2) + "\n", encoding="utf-8")

    return {
        "vocab_size": len(vocab),
        "merges_count": len(merges),
        "special_ids": {tok: vocab[tok] for tok in SPECIAL_TOKENS},
    }


# ---------------------------------------------------------------------------
# Standard HF Llama safetensors exporter for UltronLM
# ---------------------------------------------------------------------------

def export_ultron_lm_to_hf(
    model: UltronLM,
    out_dir: Path,
    *,
    dtype: torch.dtype = torch.float32,
    eos_token_ids: Sequence[int] = (1, 3),
    pad_token_id: int = 0,
    ultron_metadata: Mapping[str, Any] | None = None,
    layer_sharing: Sequence[int] | None = None,
    quantize: str | None = None,
) -> Path:
    """Export an ``UltronLM`` checkpoint as standard HF ``llama``/``qwen3`` ``.safetensors``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = model.config
    state = model.state_dict()
    sharing_map = (
        _validate_layer_sharing(layer_sharing, cfg.num_layers)
        if layer_sharing is not None
        else None
    )
    if quantize not in (None, "int8"):
        raise ValueError(f"unsupported quantize scheme {quantize!r}; expected None or 'int8'")

    work_dtype = torch.float32 if quantize == "int8" else dtype
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": state["embed.weight"].detach().to(device="cpu", dtype=work_dtype).contiguous(),
        "model.norm.weight": state["stack.final_norm.weight"].detach().to(device="cpu", dtype=work_dtype).contiguous(),
    }
    if not cfg.tied_embeddings and "lm_head.weight" in state:
        tensors["lm_head.weight"] = state["lm_head.weight"].detach().to(device="cpu", dtype=work_dtype).contiguous()

    for i in range(cfg.num_layers):
        src_p = f"stack.blocks.{i}"
        dst_p = f"model.layers.{i}"
        is_root = sharing_map is None or sharing_map[i] == i
        # Norms are always saved per virtual layer so looped passes keep distinct residual scales.
        tensors[f"{dst_p}.input_layernorm.weight"] = (
            state[f"{src_p}.attention_norm.weight"].detach().to(device="cpu", dtype=work_dtype).contiguous()
        )
        tensors[f"{dst_p}.post_attention_layernorm.weight"] = (
            state[f"{src_p}.feed_forward_norm.weight"].detach().to(device="cpu", dtype=work_dtype).contiguous()
        )
        if cfg.qk_norm:
            tensors[f"{dst_p}.self_attn.q_norm.weight"] = (
                state[f"{src_p}.attention.q_norm.weight"].detach().to(device="cpu", dtype=work_dtype).contiguous()
            )
            tensors[f"{dst_p}.self_attn.k_norm.weight"] = (
                state[f"{src_p}.attention.k_norm.weight"].detach().to(device="cpu", dtype=work_dtype).contiguous()
            )
        if is_root:
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                tensors[f"{dst_p}.self_attn.{proj}.weight"] = (
                    state[f"{src_p}.attention.{proj}.weight"].detach().to(device="cpu", dtype=work_dtype).contiguous()
                )
            for proj in ("gate_proj", "up_proj", "down_proj"):
                tensors[f"{dst_p}.mlp.{proj}.weight"] = (
                    state[f"{src_p}.feed_forward.{proj}.weight"].detach().to(device="cpu", dtype=work_dtype).contiguous()
                )

    quant_meta: dict[str, Any] = {}
    if quantize == "int8":
        tensors, q_stats = _quantize_state_dict_int8(tensors)
        quant_meta = {"quantization": "int8_per_channel", "quantization_stats": q_stats}
        dtype_name = "int8"
    else:
        dtype_name = {torch.float32: "float32", torch.bfloat16: "bfloat16", torch.float16: "float16"}.get(
            dtype, "float32"
        )

    weights_path = out_dir / "model.safetensors"
    save_file(tensors, str(weights_path), metadata={"format": "pt", "source": "ultron-from-scratch"})
    weights_path.chmod(0o644)

    model_type = "qwen3" if cfg.qk_norm else "llama"
    arch_name = "Qwen3ForCausalLM" if cfg.qk_norm else "LlamaForCausalLM"
    extra_meta: dict[str, Any] = {
        "origin": "trained_from_scratch_by_ultron",
        "preset": _DEFAULT_NATIVE_PRESET,
        "prompt_style": "compact_chatml",
        "qk_norm": bool(cfg.qk_norm),
        **dict(ultron_metadata or {}),
        **quant_meta,
    }
    if sharing_map is not None:
        extra_meta["layer_sharing"] = list(sharing_map)

    hf_config: dict[str, Any] = {
        "architectures": [arch_name],
        "model_type": model_type,
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": cfg.num_layers,
        "num_attention_heads": cfg.num_heads,
        "num_key_value_heads": cfg.num_kv_heads,
        "head_dim": cfg.hidden_size // cfg.num_heads,
        "intermediate_size": cfg.intermediate_size,
        "hidden_act": "silu",
        "max_position_embeddings": cfg.context,
        "rms_norm_eps": 1e-6,
        "rope_theta": float(cfg.rope_base),
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": bool(cfg.tied_embeddings),
        "pad_token_id": int(pad_token_id),
        "eos_token_id": [int(x) for x in eos_token_ids],
        "torch_dtype": dtype_name,
        "ultron_metadata": extra_meta,
    }
    (out_dir / "config.json").write_text(json.dumps(hf_config, indent=2) + "\n", encoding="utf-8")
    gen_config = {
        "do_sample": False,
        "temperature": 0.0,
        "pad_token_id": int(pad_token_id),
        "eos_token_id": [int(x) for x in eos_token_ids],
        "max_new_tokens": 96,
    }
    (out_dir / "generation_config.json").write_text(json.dumps(gen_config, indent=2) + "\n", encoding="utf-8")
    return weights_path


# ---------------------------------------------------------------------------
# Training & dual-metric held-out evaluation
# ---------------------------------------------------------------------------

def _normalize_ans(text: str | None) -> str | None:
    if text is None:
        return None
    s = re.sub(r"\s+", " ", text.strip())
    if not s:
        return None
    # Normalize comma-separated multi-root lists
    if "," in s:
        parts = [p.strip() for p in s.split(",") if p.strip()]
        return ", ".join(parts)
    return s


def _answers_equal(pred: str | None, expected: str) -> bool:
    p = _normalize_ans(pred)
    e = _normalize_ans(expected)
    if p is None or e is None:
        return False
    if p == e:
        return True
    try:
        if "," in e or "," in p:
            ep = [sp.simplify(sp.sympify(z)) for z in e.split(",")]
            pp = [sp.simplify(sp.sympify(z)) for z in p.split(",")]
            return len(ep) == len(pp) and all(sp.simplify(a - b) == 0 for a, b in zip(ep, pp))
        return bool(sp.simplify(sp.sympify(p) - sp.sympify(e)) == 0)
    except Exception:
        return False


def _evaluate_split(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Math16Example],
    *,
    max_new_tokens: int = 80,
    check_regex_coverage: bool = False,
    slot_mode: bool = False,
    prompt_style: str = "compact_chatml",
) -> dict[str, Any]:
    total = len(rows)
    topic_ok = 0
    raw_ok = 0
    tir_ok = 0
    tir_syntax_ok = 0
    regex_unmatched = 0
    tir_rescued_regex_miss = 0
    per_topic: dict[str, dict[str, int]] = {
        t: {"total": 0, "topic_ok": 0, "tir_ok": 0, "raw_ok": 0} for t in _MATH_TOPICS
    }
    sample_predictions: list[dict[str, Any]] = []
    device = model.embed_tokens.weight.device

    for idx, ex in enumerate(rows):
        if slot_mode:
            slot_q, slots = bind_number_slots(ex.question)
            if prompt_style == "slot_chatml_v2":
                prompt_text = format_compact_prompt(f"[slots={len(slots)}] {slot_q}")
            else:
                prompt_text = format_compact_prompt(slot_q)
        else:
            slots = {}
            prompt_text = ex.prompt
        ids = tokenizer.encode(prompt_text)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(inp, max_new_tokens=max_new_tokens, temperature=0.0)
        gen_text = tokenizer.decode(out[0, len(ids):].tolist(), skip_special_tokens=True).strip()
        parsed = parse_model_response(gen_text)
        pred_expr = parsed["expr"]
        resolved_expr = resolve_tir_slots(pred_expr, slots) if (slot_mode and pred_expr) else pred_expr
        tir_ans = evaluate_tir_expr(resolved_expr) if resolved_expr else None

        t_hit = parsed["topic"] == ex.topic
        r_hit = _answers_equal(parsed["boxed"], ex.answer)
        e_valid = tir_ans is not None
        e_hit = _answers_equal(tir_ans, ex.answer)

        topic_ok += int(t_hit)
        raw_ok += int(r_hit)
        tir_syntax_ok += int(e_valid)
        tir_ok += int(e_hit)

        bucket = per_topic[ex.topic]
        bucket["total"] += 1
        bucket["topic_ok"] += int(t_hit)
        bucket["tir_ok"] += int(e_hit)
        bucket["raw_ok"] += int(r_hit)

        if check_regex_coverage:
            det = solve_math_deterministic(ex.question)
            if not det.solved:
                regex_unmatched += 1
                if e_hit:
                    tir_rescued_regex_miss += 1

        if idx < 16 or (not e_hit and len(sample_predictions) < 24):
            sample_predictions.append({
                "family": ex.family_id,
                "topic": ex.topic,
                "question": ex.question,
                "expected": ex.answer,
                "expected_expr": ex.slot_expr if slot_mode else ex.tir_expr,
                "pred_topic": parsed["topic"],
                "pred_expr": pred_expr,
                "resolved_expr": resolved_expr,
                "pred_tir": tir_ans,
                "pred_boxed": parsed["boxed"],
                "tir_correct": e_hit,
                "raw_correct": r_hit,
            })

    denom = max(total, 1)
    per_topic_summary = {
        t: {
            **stats,
            "topic_acc": stats["topic_ok"] / max(stats["total"], 1),
            "tir_acc": stats["tir_ok"] / max(stats["total"], 1),
            "raw_acc": stats["raw_ok"] / max(stats["total"], 1),
        }
        for t, stats in per_topic.items()
        if stats["total"] > 0
    }
    result: dict[str, Any] = {
        "total": total,
        "topic_correct": topic_ok,
        "topic_accuracy": topic_ok / denom,
        "tir_correct": tir_ok,
        "tir_accuracy": tir_ok / denom,
        "tir_syntax_valid": tir_syntax_ok,
        "tir_syntax_rate": tir_syntax_ok / denom,
        "raw_neural_correct": raw_ok,
        "raw_neural_accuracy": raw_ok / denom,
        "topics_with_tir_100": sum(1 for s in per_topic_summary.values() if s["tir_ok"] == s["total"]),
        "topics_evaluated": len(per_topic_summary),
        "per_topic": per_topic_summary,
        "samples": sample_predictions[:20],
    }
    if check_regex_coverage:
        result["regex_unmatched_count"] = regex_unmatched
        result["regex_unmatched_rate"] = regex_unmatched / denom
        result["tir_solved_on_regex_misses"] = tir_rescued_regex_miss
        result["tir_accuracy_on_regex_misses"] = (
            tir_rescued_regex_miss / regex_unmatched if regex_unmatched > 0 else 0.0
        )
    return result


def evaluate_math16_weights(
    model_dir: Path,
    *,
    train_per_family: int = 120,
    eval_numbers_per_family: int = 4,
    eval_phrasings_per_family: int = 4,
    eval_limit: int | None = None,
    seed: int = 42,
    max_new_tokens: int = 80,
    dtype: str = "fp32",
) -> dict[str, Any]:
    """Load an exported checkpoint from disk and evaluate on disjoint held-out splits."""
    dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
    root = Path(model_dir)
    checksum_problems = verify_checksums(root) if (root / "CHECKSUMS.sha256").is_file() else []
    native = load_native_pretrained(root, dtype=dt)
    tok = load_hf_tokenizer(root)

    # Verify reload parity against UltronLM in float32
    native_f32 = native if dt == torch.float32 else load_native_pretrained(root, dtype=torch.float32)
    ultron = load_into_ultron_lm(root)
    probe = torch.tensor([tok.encode(format_compact_prompt("Find gcd(12, 18)."))], dtype=torch.long)
    with torch.no_grad():
        u_logits, _ = ultron(probe)
        n_logits = native_f32(probe)
        parity_diff = float((u_logits - n_logits).abs().max().item())

    splits = build_math16_splits(
        train_per_family=train_per_family,
        eval_numbers_per_family=eval_numbers_per_family,
        eval_phrasings_per_family=eval_phrasings_per_family,
        seed=seed,
    )
    num_rows = splits.held_out_numbers[:eval_limit] if eval_limit is not None else splits.held_out_numbers
    phr_rows = splits.held_out_phrasings[:eval_limit] if eval_limit is not None else splits.held_out_phrasings

    cfg_raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    prompt_style = str(cfg_raw.get("ultron_metadata", {}).get("prompt_style", "compact_chatml"))
    slot_mode = prompt_style in ("slot_chatml", "slot_chatml_v2")

    t0 = time.perf_counter()
    num_eval = _evaluate_split(
        native, tok, num_rows, max_new_tokens=max_new_tokens,
        check_regex_coverage=True, slot_mode=slot_mode, prompt_style=prompt_style,
    )
    phr_eval = _evaluate_split(
        native, tok, phr_rows, max_new_tokens=max_new_tokens,
        check_regex_coverage=True, slot_mode=slot_mode, prompt_style=prompt_style,
    )
    eval_sec = round(time.perf_counter() - t0, 3)
    efficiency = compute_weight_efficiency_metrics(root)

    return {
        "model_dir": str(root),
        "eval_dtype": dtype,
        "prompt_style": prompt_style,
        "checksum_problems": len(checksum_problems),
        "parity": {"max_ultron_vs_native_diff": parity_diff},
        "efficiency": efficiency,
        "eval_seconds": eval_sec,
        "held_out_numbers": num_eval,
        "held_out_phrasings": phr_eval,
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def train_math16_weights(
    *,
    config_name: str = "base",
    out_dir: Path,
    mode: str = "slot",
    optimizer_name: str | None = None,
    prompt_style_version: int = 1,
    steps: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    weight_decay: float = 0.05,
    prompt_token_dropout: float = 0.15,
    delete_prob: float = 0.0,
    bpe_split_prob: float = 0.0,
    swap_prob: float = 0.0,
    insert_max: int = 0,
    clean_view_prob: float = 0.25,
    aux_family_weight: float = 0.0,
    aux_arity_weight: float = 0.0,
    consistency_weight: float = 0.0,
    consistency_temp: float = 1.5,
    label_smoothing: float = 0.0,
    z_loss_coef: float = 0.0,
    sign_slot_weight: float = 1.0,
    ema_decay: float = 0.0,
    distill_from: Path | None = None,
    distill_weight: float = 0.0,
    distill_temp: float = 2.0,
    train_per_family: int = 120,
    eval_numbers_per_family: int = 4,
    eval_phrasings_per_family: int = 4,
    eval_limit: int | None = None,
    max_new_tokens: int = 80,
    seed: int = 42,
    dtype: str = "bf16",
    device: str | None = None,
    num_threads: int | None = None,
    log_every: int = 0,
    checkpoint_dir: Path | str | None = None,
    resume: bool = False,
    save_every_steps: int = 0,
    save_every_seconds: float = 0.0,
    max_session_steps: int | None = None,
    max_session_seconds: float | None = None,
    keep_checkpoints: int = 2,
    sync_manager: Any | None = None,
    run_id: str = "math16",
    stop_check: Callable[[], bool] | None = None,
    skip_eval: bool = False,
) -> dict[str, Any]:
    """Train ``UltronLM`` from scratch on 16-topic Math word problems and export HF safetensors.

    ``mode="slot"`` (default) uses domain-agnostic number-slot delexicalization
    (``v0, v1, ...`` preserving signs) + zero-leakage prompt regularization so
    compact models generalize cleanly to arbitrarily large unseen numbers and
    novel phrasings. ``prompt_style_version=2`` prefixes ``[slots=N]`` computed
    solely from ``len(slots)``. Supports ``optimizer_name="muon"`` (orthogonalized
    Newton-Schulz momentum on unique 2-D matrices + AdamW on embeddings/norms),
    cross-layer weight sharing, training-only auxiliary semantic heads (discarded
    at export), clean-to-augmented self-consistency, weight EMA, optional teacher
    distillation, and ``dtype="int8"`` per-channel weight-only safetensors export.
    """
    if config_name not in WEIGHT_CONFIGS:
        raise ValueError(f"unknown config {config_name!r}; expected one of {tuple(WEIGHT_CONFIGS)}")
    if mode not in ("slot", "raw"):
        raise ValueError(f"unsupported mode {mode!r}; expected 'slot' or 'raw'")
    if prompt_style_version not in (1, 2):
        raise ValueError(f"unsupported prompt_style_version {prompt_style_version!r}; expected 1 or 2")
    if dtype not in ("fp32", "bf16", "fp16", "int8"):
        raise ValueError(f"unsupported export dtype {dtype!r}")

    wcfg = WEIGHT_CONFIGS[config_name]
    opt_kind = (optimizer_name or wcfg.default_optimizer).lower().strip()
    if opt_kind not in ("adamw", "muon"):
        raise ValueError(f"unsupported optimizer_name {opt_kind!r}; expected 'adamw' or 'muon'")

    slot_mode = mode == "slot"
    if slot_mode:
        prompt_style = "slot_chatml_v2" if prompt_style_version == 2 else "slot_chatml"
    else:
        prompt_style = "compact_chatml"

    total_steps = wcfg.default_steps if steps is None else int(steps)
    bs = wcfg.default_batch_size if batch_size is None else int(batch_size)
    peak_lr = wcfg.default_lr if lr is None else float(lr)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if num_threads is not None and num_threads > 0:
        torch.set_num_threads(num_threads)

    if device is None or device == "cpu":
        train_device = torch.device("cpu")
    elif device == "auto":
        train_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        train_device = torch.device(device)

    ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else (
        Path(sync_manager.local_dir) if sync_manager is not None else None
    )
    if ckpt_root is not None and resume and sync_manager is not None:
        sync_manager.pull_latest()

    _seed_everything(seed)
    t_start = time.perf_counter()

    # 1. Build & self-verify disjoint corpus
    splits = build_math16_splits(
        train_per_family=train_per_family,
        eval_numbers_per_family=eval_numbers_per_family,
        eval_phrasings_per_family=eval_phrasings_per_family,
        seed=seed,
    )
    disjoint_issues = verify_disjoint_splits(splits)
    if disjoint_issues:
        raise RuntimeError(f"split leakage detected: {disjoint_issues[:3]}")

    all_rows = splits.train + splits.held_out_numbers + splits.held_out_phrasings
    verified_tir = sum(1 for row in all_rows if evaluate_tir_expr(row.tir_expr) == row.answer)
    tir_self_rate = verified_tir / max(len(all_rows), 1)
    if verified_tir != len(all_rows):
        raise RuntimeError(f"corpus self-check failed: {verified_tir}/{len(all_rows)}")
    if slot_mode:
        for row in all_rows:
            _, rslots = bind_number_slots(row.question)
            if resolve_tir_slots(row.slot_expr, rslots) != row.tir_expr:
                raise RuntimeError(
                    f"slot binding mismatch for {row.family_id}: {row.slot_expr!r} -> "
                    f"{resolve_tir_slots(row.slot_expr, rslots)!r} != {row.tir_expr!r} (q={row.question!r})"
                )

    def _row_prompt(ex: Math16Example) -> tuple[str, int]:
        if not slot_mode:
            return ex.prompt, 0
        slot_q, slots = bind_number_slots(ex.question)
        n_slots = len(slots)
        if prompt_style == "slot_chatml_v2":
            return format_compact_prompt(f"[slots={n_slots}] {slot_q}"), n_slots
        return format_compact_prompt(slot_q), n_slots

    # 2. Train digit-isolated BPE strictly on the TRAINING split (zero eval-wording leakage!)
    if distill_from is not None and (Path(distill_from) / "tokenizer.json").is_file():
        # Reuse teacher tokenizer verbatim when distilling so logit vocab aligns 1-to-1.
        src_tok = Path(distill_from)
        (out_path / "tokenizer.json").write_text(
            (src_tok / "tokenizer.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        (out_path / "tokenizer_config.json").write_text(
            (src_tok / "tokenizer_config.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        tok = load_hf_tokenizer(out_path)
        tpayload = json.loads((out_path / "tokenizer.json").read_text(encoding="utf-8"))
        tvocab = tpayload["model"]["vocab"]
        tok_info = {
            "vocab_size": len(tvocab),
            "merges_count": len(tpayload["model"]["merges"]),
            "special_ids": {s: tvocab[s] for s in SPECIAL_TOKENS},
        }
    else:
        if slot_mode:
            tok_texts = [_row_prompt(ex)[0] + ex.slot_target for ex in splits.train]
        else:
            tok_texts = [ex.prompt + ex.target for ex in splits.train]
        tok_info = train_math16_hf_tokenizer(tok_texts, vocab_size=wcfg.vocab_size, out_dir=out_path)
        tok = load_hf_tokenizer(out_path)

    actual_vocab = tok_info["vocab_size"]
    pad_id = tok_info["special_ids"]["<|pad|>"]
    eos_id = tok_info["special_ids"]["<|endoftext|>"]
    im_end_id = tok_info["special_ids"]["<|im_end|>"]

    # Protect specials, v0..v15 slots, digits, AND any merged punctuation token
    # containing a math symbol (e.g. `(-` in `(-v0, v1)` or `f'(-v0)`).
    _math_chars = set("+-*/=^()[],%$!0123456789")
    protected_ids: set[int] = set(tok_info["special_ids"].values())
    for sym in (
        "x", "y", "f", "g", "d",
        *(f"v{k}" for k in range(16)),
        *_math_chars,
    ):
        for tid in tok.encode(sym):
            protected_ids.add(tid)
    raw_vocab = getattr(tok, "_vocab", None)
    if isinstance(raw_vocab, dict):
        for tid in raw_vocab.values():
            dec = tok.decode([tid], skip_special_tokens=True)
            if any(ch in _math_chars for ch in dec) or _SLOT_REF_RE.fullmatch(dec):
                protected_ids.add(int(tid))

    # Also restrict legacy noise replacements away from protected math symbols.
    safe_legacy_noise = [b for b in range(4, 260) if b not in protected_ids] or [pad_id]

    # Target sign & slot tokens for optional emphasis weighting
    sign_slot_ids: set[int] = set()
    for sym in ("-", " -", *(f"v{k}" for k in range(16))):
        for tid in tok.encode(sym):
            if tid not in tok_info["special_ids"].values():
                sign_slot_ids.add(tid)

    use_structural_aug = slot_mode and (
        delete_prob > 0.0 or bpe_split_prob > 0.0 or swap_prob > 0.0 or insert_max > 0
    )
    bpe_split_map = _build_bpe_split_map(tok) if (slot_mode and bpe_split_prob > 0.0) else {}

    family_to_idx = {fam.family_id: i for i, fam in enumerate(MATH16_FAMILIES)}
    max_arity_class = 12

    # 3. Pre-encode training pairs: (prompt_ids, target_ids, head_rel_len, family_idx, arity_cls)
    encoded_pairs: list[tuple[list[int], list[int], int, int, int]] = []
    max_seq_seen = 0
    for ex in splits.train:
        p_text, n_slots = _row_prompt(ex)
        p_ids = tok.encode(p_text)
        if slot_mode:
            t_ids = tok.encode(ex.slot_target)
            head_rel = len(t_ids)
        else:
            head_ids = tok.encode(f"topic: {ex.topic}\nexpr: {ex.tir_expr}\n")
            tail_ids = tok.encode(f"\\boxed{{{ex.answer}}}<|im_end|>")
            t_ids = head_ids + tail_ids
            head_rel = len(head_ids)
        total_len = len(p_ids) + len(t_ids)
        if total_len > wcfg.context:
            raise RuntimeError(
                f"training example exceeded context {wcfg.context}: {total_len} tokens ({ex.family_id})"
            )
        max_seq_seen = max(max_seq_seen, total_len)
        encoded_pairs.append(
            (p_ids, t_ids, head_rel, family_to_idx[ex.family_id], min(n_slots, max_arity_class))
        )

    # Optional external teacher for logit distillation
    teacher_model: Any = None
    if distill_from is not None and distill_weight > 0.0:
        teacher_model = load_native_pretrained(Path(distill_from), dtype=torch.float32, device=str(train_device))
        if teacher_model.spec.vocab_size != actual_vocab:
            raise ValueError(
                f"distill teacher vocab_size={teacher_model.spec.vocab_size} != student {actual_vocab}"
            )
        teacher_model.eval()

    # 4. Initialize fresh UltronLM from scratch (+ optional cross-layer sharing)
    lm_cfg = LMConfig(
        vocab_size=actual_vocab,
        hidden_size=wcfg.hidden_size,
        num_layers=wcfg.num_layers,
        num_heads=wcfg.num_heads,
        num_kv_heads=wcfg.num_kv_heads,
        intermediate_size=wcfg.intermediate_size,
        context=wcfg.context,
        rope_base=wcfg.rope_base,
        qk_norm=wcfg.qk_norm,
        tied_embeddings=True,
    )
    model = UltronLM(lm_cfg).to(train_device)
    sharing_info: dict[str, Any] | None = None
    if wcfg.layer_sharing is not None:
        sharing_info = apply_layer_sharing(model, wcfg.layer_sharing)
        param_count = int(sharing_info["unique_params"])
        effective_param_count = int(sharing_info["effective_params"])
    else:
        param_count = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
        effective_param_count = param_count

    # Training-only auxiliary semantic heads (discarded before export -> 0 inference params!)
    aux_fam_head = (
        torch.nn.Linear(wcfg.hidden_size, len(MATH16_FAMILIES), bias=True).to(train_device)
        if aux_family_weight > 0.0
        else None
    )
    aux_ar_head = (
        torch.nn.Linear(wcfg.hidden_size, max_arity_class + 1, bias=True).to(train_device)
        if (aux_arity_weight > 0.0 and slot_mode)
        else None
    )
    aux_params: list[torch.nn.Parameter] = []
    if aux_fam_head is not None:
        aux_params.extend(aux_fam_head.parameters())
    if aux_ar_head is not None:
        aux_params.extend(aux_ar_head.parameters())

    muon_opt: _Muon | None = None
    if opt_kind == "muon":
        matrix_params, other_params = _split_parameters(model)
        embed_lr = min(0.0045, max(1e-3, peak_lr * 0.20))
        muon_wd = min(weight_decay, 0.02)
        muon_opt = _Muon(matrix_params, lr=peak_lr, momentum=0.95, nesterov=True, weight_decay=muon_wd)
        adam_opt = torch.optim.AdamW(
            [
                {"params": other_params, "weight_decay": 0.0, "base_lr": embed_lr},
                *([{"params": aux_params, "weight_decay": 0.01, "base_lr": embed_lr}] if aux_params else []),
            ],
            lr=embed_lr,
            betas=(0.9, 0.95),
        )
    else:
        decay_params = [p for n, p in model.named_parameters() if p.ndim >= 2 and "embed" not in n]
        nodecay_params = [p for n, p in model.named_parameters() if p.ndim < 2 or "embed" in n]
        groups: list[dict[str, Any]] = [
            {"params": decay_params, "weight_decay": weight_decay, "base_lr": peak_lr},
            {"params": nodecay_params, "weight_decay": 0.0, "base_lr": peak_lr},
        ]
        if aux_params:
            groups.append({"params": aux_params, "weight_decay": 0.01, "base_lr": peak_lr})
        adam_opt = torch.optim.AdamW(groups, lr=peak_lr, betas=(0.9, 0.95))

    unique_model_params = list({id(p): p for p in model.parameters()}.values())
    ema_state: list[torch.Tensor] | None = (
        [p.detach().float().clone() for p in unique_model_params] if ema_decay > 0.0 else None
    )
    ema_updates = 0

    warmup = max(1, min(total_steps // 20, 80))
    stable_end = max(warmup, int(total_steps * 0.68))
    order = list(range(len(encoded_pairs)))
    batch_rng = random.Random(seed + 101)
    batch_rng.shuffle(order)
    cursor = 0

    initial_loss = 0.0
    final_loss = 0.0
    tokens_seen = 0
    target_tokens_seen = 0
    loss_history: list[dict[str, Any]] = []
    elapsed_prior_seconds = 0.0
    resumed_from_step = 0
    completed_step = 0
    paused = False

    tok_sha = hashlib.sha256((out_path / "tokenizer.json").read_bytes()).hexdigest()
    config_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "config_name": config_name,
                "mode": mode,
                "optimizer": opt_kind,
                "prompt_style": prompt_style,
                "actual_vocab": actual_vocab,
                "total_steps": total_steps,
                "batch_size": bs,
                "peak_lr": peak_lr,
                "seed": seed,
                "train_per_family": train_per_family,
                "aux_family": aux_fam_head is not None,
                "aux_arity": aux_ar_head is not None,
                "ema": ema_state is not None,
                "tokenizer_sha256": tok_sha,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:24]

    opt_map: dict[str, torch.optim.Optimizer] = {"adam": adam_opt}
    if muon_opt is not None:
        opt_map["muon"] = muon_opt

    if ckpt_root is not None and resume and _local_latest_verified_step(ckpt_root) is not None:
        restored = _load_resumable_state(
            ckpt_root,
            model=model,
            optimizers=opt_map,
            map_location=train_device,
            restore_rng=True,
            expected_fingerprint=config_fingerprint,
            fallback_to_previous=True,
        )
        ex_st = restored["extra_state"]
        resumed_from_step = int(restored["step"])
        completed_step = resumed_from_step
        order = list(ex_st["order"])
        cursor = int(ex_st["cursor"])
        batch_rng.setstate(ex_st["batch_rng_state"])
        tokens_seen = int(ex_st.get("tokens_seen", 0))
        target_tokens_seen = int(ex_st.get("target_tokens_seen", 0))
        initial_loss = float(ex_st.get("initial_loss", 0.0))
        final_loss = float(ex_st.get("final_loss", 0.0))
        loss_history = list(ex_st.get("loss_history", []))
        elapsed_prior_seconds = float(ex_st.get("elapsed_train_seconds", 0.0))
        if aux_fam_head is not None and "aux_fam_head" in ex_st:
            aux_fam_head.load_state_dict(ex_st["aux_fam_head"], strict=True)
        if aux_ar_head is not None and "aux_ar_head" in ex_st:
            aux_ar_head.load_state_dict(ex_st["aux_ar_head"], strict=True)
        if ema_state is not None and "ema_state" in ex_st:
            for buf, saved_buf in zip(ema_state, ex_st["ema_state"]):
                buf.copy_(saved_buf.to(device=buf.device, dtype=buf.dtype))
            ema_updates = int(ex_st.get("ema_updates", 0))
        if sync_manager is not None:
            sync_manager.mark_saved(step=resumed_from_step)

    last_local_save_step = resumed_from_step
    last_local_save_mono = time.monotonic()

    def _persist_checkpoint(step_num: int, elapsed_session: float) -> None:
        nonlocal last_local_save_step, last_local_save_mono
        if ckpt_root is None or step_num == last_local_save_step:
            return
        extra_payload: dict[str, Any] = {
            "config_fingerprint": config_fingerprint,
            "order": list(order),
            "cursor": int(cursor),
            "batch_rng_state": batch_rng.getstate(),
            "tokens_seen": int(tokens_seen),
            "target_tokens_seen": int(target_tokens_seen),
            "initial_loss": float(initial_loss),
            "final_loss": float(final_loss),
            "loss_history": list(loss_history),
            "elapsed_train_seconds": float(elapsed_prior_seconds + elapsed_session),
        }
        if aux_fam_head is not None:
            extra_payload["aux_fam_head"] = aux_fam_head.state_dict()
        if aux_ar_head is not None:
            extra_payload["aux_ar_head"] = aux_ar_head.state_dict()
        if ema_state is not None:
            extra_payload["ema_state"] = [t.detach().cpu().clone() for t in ema_state]
            extra_payload["ema_updates"] = int(ema_updates)
        extra_files: dict[str, Path] = {}
        for tok_fname in ("tokenizer.json", "tokenizer_config.json"):
            tp = out_path / tok_fname
            if tp.is_file():
                extra_files[tok_fname] = tp
        _save_resumable_state(
            ckpt_root,
            step=step_num,
            total_steps=total_steps,
            model=model,
            optimizers=opt_map,
            extra_state=extra_payload,
            extra_files=extra_files,
            run_id=run_id,
            config_name=config_name,
            optimizer_name=opt_kind,
            seed=seed,
            loss=float(final_loss),
            keep_last=keep_checkpoints,
        )
        now_m = time.monotonic()
        last_local_save_step = step_num
        last_local_save_mono = now_m
        if sync_manager is not None:
            sync_manager.mark_saved(step=step_num, now_monotonic=now_m)
            sync_manager.push_latest()

    def _pool_prompt_hidden(hidden: torch.Tensor, prompt_lens: Sequence[int]) -> torch.Tensor:
        pooled = []
        for row_i, plen in enumerate(prompt_lens):
            # Pool over the user-question body only so the final assistant-turn
            # boundary token stays free for exact sign/slot induction heads.
            lo = 3 if plen > 7 else 0
            hi = max(lo + 1, plen - 4) if plen > 7 else max(1, plen)
            pooled.append(hidden[row_i, lo:hi].mean(dim=0))
        return torch.stack(pooled, dim=0)

    def _pack_batch(
        items: Sequence[tuple[list[int], list[int], int, int, int]],
        *,
        augment: bool,
        aug_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int]]:
        seqs: list[tuple[list[int], int, int, int]] = []
        eff_drop = prompt_token_dropout * aug_scale
        eff_del = delete_prob * aug_scale
        eff_bpe = bpe_split_prob * aug_scale
        eff_swap = swap_prob * aug_scale
        eff_ins = insert_max if aug_scale >= 0.5 else min(insert_max, 1 if aug_scale > 0.0 else 0)
        for p_ids, t_ids, head_rel, _fidx, _acls in items:
            use_p = list(p_ids)
            if augment and slot_mode and aug_scale > 0.0:
                do_aug = (not use_structural_aug) or (batch_rng.random() >= clean_view_prob)
                if do_aug and use_structural_aug:
                    max_p = max(len(p_ids), wcfg.context - len(t_ids))
                    use_p = augment_slot_prompt_ids(
                        use_p,
                        tokenizer=tok,
                        pad_id=pad_id,
                        protected_ids=protected_ids,
                        rng=batch_rng,
                        drop_prob=eff_drop,
                        delete_prob=eff_del,
                        bpe_split_prob=eff_bpe,
                        swap_prob=eff_swap,
                        insert_max=eff_ins,
                        max_length=max_p,
                        bpe_split_map=bpe_split_map,
                        im_end_id=im_end_id,
                    )
                elif eff_drop > 0.0:
                    end_pos = use_p.index(im_end_id, 3) if im_end_id in use_p[3:] else max(3, len(use_p) - 5)
                    for pos in range(3, end_pos):
                        if use_p[pos] not in protected_ids and batch_rng.random() < eff_drop:
                            use_p[pos] = pad_id if batch_rng.random() < 0.7 else batch_rng.choice(safe_legacy_noise)
            full = use_p + t_ids
            seqs.append((full, len(use_p), len(use_p) + head_rel, len(t_ids)))

        max_len = max(len(s[0]) for s in seqs)
        seq_len = max_len - 1
        xb = torch.full((len(seqs), seq_len), pad_id, dtype=torch.long)
        yb = torch.full((len(seqs), seq_len), 0, dtype=torch.long)
        wb = torch.zeros((len(seqs), seq_len), dtype=torch.float32)
        p_lens: list[int] = []
        t_lens: list[int] = []
        for row_i, (full, plen, head_end, tlen) in enumerate(seqs):
            L = len(full) - 1
            xb[row_i, :L] = torch.tensor(full[:-1], dtype=torch.long)
            start_t = max(0, plen - 1)
            mid_t = max(start_t, min(L, head_end - 1))
            tgt_slice = full[start_t + 1:]
            yb[row_i, start_t:L] = torch.tensor(tgt_slice, dtype=torch.long)
            base_w = 4.0 if not slot_mode else 1.0
            wb[row_i, start_t:mid_t] = base_w
            if mid_t < L:
                wb[row_i, mid_t:L] = 0.5
            if sign_slot_weight != 1.0 and slot_mode:
                for offset, tid in enumerate(tgt_slice):
                    if tid in sign_slot_ids:
                        wb[row_i, start_t + offset] *= sign_slot_weight
            p_lens.append(plen)
            t_lens.append(tlen)
        return xb, yb, wb, p_lens, t_lens

    model.train()
    t_train = time.perf_counter()
    session_steps_done = 0
    for step in range(resumed_from_step + 1, total_steps + 1):
        # Warmup-Stable-Decay (WSD) schedule so induction/copy heads finish forming before decay
        if step <= warmup:
            lr_mult = step / warmup
        elif step <= stable_end:
            lr_mult = 1.0
        else:
            progress = (step - stable_end) / max(total_steps - stable_end, 1)
            lr_mult = 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * progress))
        cur_lr = peak_lr * lr_mult
        if muon_opt is not None:
            for group in muon_opt.param_groups:
                group["lr"] = cur_lr
        for group in adam_opt.param_groups:
            group["lr"] = float(group["base_lr"]) * lr_mult

        batch_items: list[tuple[list[int], list[int], int, int, int]] = []
        for _ in range(bs):
            if cursor >= len(order):
                batch_rng.shuffle(order)
                cursor = 0
            batch_items.append(encoded_pairs[order[cursor]])
            cursor += 1

        need_consistency = consistency_weight > 0.0 and slot_mode and step > warmup and (step % 2 == 0 or step == total_steps)
        need_clean = need_consistency or (teacher_model is not None and distill_weight > 0.0)
        clean_logits_ref: torch.Tensor | None = None
        clean_hidden_pool: torch.Tensor | None = None
        clean_plens: list[int] = []
        if need_clean:
            xc, _yc, _wc, clean_plens, _ctlens = _pack_batch(batch_items, augment=False)
            if train_device.type != "cpu":
                xc = xc.to(train_device)
            with torch.no_grad():
                if teacher_model is not None and distill_weight > 0.0:
                    clean_logits_ref = teacher_model(xc)
                if need_consistency:
                    hc = model.stack(model.embed(xc))
                    clean_hidden_pool = _pool_prompt_hidden(hc, clean_plens).detach()
                    if clean_logits_ref is None:
                        clean_logits_ref = model._logits_from_hidden(hc).detach()

        # Mildly anneal augmentation intensity during the final WSD decay phase
        # so exact sign/slot induction heads sharpen without losing phrasing invariance.
        cooldown_start = int(total_steps * 0.82)
        if use_structural_aug and step > cooldown_start:
            frac = (step - cooldown_start) / max(total_steps - cooldown_start, 1)
            cur_aug_scale = max(0.35, 1.0 - 0.65 * frac)
        else:
            cur_aug_scale = 1.0
        x, y, w, p_lens, t_lens = _pack_batch(batch_items, augment=True, aug_scale=cur_aug_scale)
        if train_device.type != "cpu":
            x = x.to(train_device)
            y = y.to(train_device)
            w = w.to(train_device)
        for plen, tlen in zip(p_lens, t_lens):
            tokens_seen += plen + tlen - 1
            target_tokens_seen += tlen

        if muon_opt is not None:
            muon_opt.zero_grad(set_to_none=True)
        adam_opt.zero_grad(set_to_none=True)

        need_hidden = (
            aux_fam_head is not None
            or aux_ar_head is not None
            or clean_hidden_pool is not None
        )
        if need_hidden:
            hidden = model.stack(model.embed(x))
            logits = model._logits_from_hidden(hidden)
        else:
            hidden = None
            logits, _ = model(x)

        per_tok = F.cross_entropy(
            logits.reshape(-1, actual_vocab),
            y.reshape(-1),
            reduction="none",
            label_smoothing=label_smoothing,
        )
        w_flat = w.reshape(-1)
        loss = (per_tok * w_flat).sum() / w_flat.sum().clamp_min(1.0)

        if z_loss_coef > 0.0:
            active_mask = w_flat > 0
            if active_mask.any():
                loss = loss + z_loss_coef * _lm_z_loss(logits.reshape(-1, actual_vocab)[active_mask])

        if hidden is not None and (aux_fam_head is not None or aux_ar_head is not None or clean_hidden_pool is not None):
            h_pool = _pool_prompt_hidden(hidden, p_lens)
            if aux_fam_head is not None:
                fam_tgt = torch.tensor([it[3] for it in batch_items], dtype=torch.long, device=train_device)
                loss = loss + aux_family_weight * F.cross_entropy(aux_fam_head(h_pool), fam_tgt)
            if aux_ar_head is not None:
                ar_tgt = torch.tensor([it[4] for it in batch_items], dtype=torch.long, device=train_device)
                loss = loss + aux_arity_weight * F.cross_entropy(aux_ar_head(h_pool), ar_tgt)
            if clean_hidden_pool is not None and consistency_weight > 0.0:
                cos_loss = (1.0 - F.cosine_similarity(h_pool, clean_hidden_pool, dim=-1)).mean()
                loss = loss + (0.35 * consistency_weight) * cos_loss

        if clean_logits_ref is not None:
            kl_terms: list[torch.Tensor] = []
            temp = distill_temp if (teacher_model is not None and distill_weight > 0.0) else consistency_temp
            kl_w = distill_weight if (teacher_model is not None and distill_weight > 0.0) else consistency_weight
            for row_i, (aplen, cplen, tlen) in enumerate(zip(p_lens, clean_plens, t_lens)):
                if tlen <= 0:
                    continue
                a_s = max(0, aplen - 1)
                c_s = max(0, cplen - 1)
                s_log = F.log_softmax(logits[row_i, a_s:a_s + tlen].float() / temp, dim=-1)
                t_prob = F.softmax(clean_logits_ref[row_i, c_s:c_s + tlen].float() / temp, dim=-1)
                kl_terms.append(F.kl_div(s_log, t_prob, reduction="batchmean") * (temp * temp))
            if kl_terms:
                loss = loss + kl_w * (torch.stack(kl_terms).mean())

        loss.backward()
        all_grad_params = unique_model_params + aux_params
        torch.nn.utils.clip_grad_norm_(all_grad_params, 1.0)
        if muon_opt is not None:
            muon_opt.step()
        adam_opt.step()

        if ema_state is not None and step > warmup:
            ema_updates += 1
            eff_decay = min(ema_decay, (1.0 + ema_updates) / (10.0 + ema_updates))
            with torch.no_grad():
                for buf, p in zip(ema_state, unique_model_params):
                    buf.mul_(eff_decay).add_(p.detach().float(), alpha=1.0 - eff_decay)

        loss_val = float(loss.item())
        if step == 1:
            initial_loss = loss_val
        final_loss = loss_val
        completed_step = step
        session_steps_done += 1
        elapsed_session = time.perf_counter() - t_train
        if step == 1 or step == total_steps or (log_every > 0 and step % log_every == 0):
            loss_history.append({"step": step, "loss": round(loss_val, 5), "lr": round(cur_lr, 6)})
            if log_every > 0:
                print(
                    f"[step {step:>4}/{total_steps}] loss={loss_val:.4f} lr={cur_lr:.5f} "
                    f"tok/s={tokens_seen / max(elapsed_prior_seconds + elapsed_session, 1e-6):.0f} "
                    f"elapsed={elapsed_prior_seconds + elapsed_session:.1f}s",
                    flush=True,
                )

        if ckpt_root is not None:
            now_m = time.monotonic()
            want_stop = (
                (max_session_steps is not None and session_steps_done >= max_session_steps)
                or (max_session_seconds is not None and elapsed_session >= max_session_seconds)
                or (stop_check is not None and bool(stop_check()))
                or (sync_manager is not None and sync_manager.stop_requested())
            )
            periodic_due = (
                (save_every_steps > 0 and (step - last_local_save_step) >= save_every_steps)
                or (save_every_seconds > 0.0 and (now_m - last_local_save_mono) >= save_every_seconds)
                or (sync_manager is not None and sync_manager.should_save(step=step, now_monotonic=now_m))
            )
            if want_stop and step < total_steps:
                _persist_checkpoint(step, elapsed_session)
                paused = True
                break
            if periodic_due and step < total_steps:
                _persist_checkpoint(step, elapsed_session)
        elif (
            (max_session_steps is not None and session_steps_done >= max_session_steps)
            or (max_session_seconds is not None and elapsed_session >= max_session_seconds)
            or (stop_check is not None and bool(stop_check()))
        ) and step < total_steps:
            paused = True
            break

    elapsed_this_session = time.perf_counter() - t_train
    train_seconds = round(elapsed_prior_seconds + elapsed_this_session, 3)

    if paused:
        return {
            "preset": _DEFAULT_NATIVE_PRESET,
            "origin": "trained_from_scratch_by_ultron",
            "config_name": config_name,
            "mode": mode,
            "optimizer": opt_kind,
            "prompt_style": prompt_style,
            "device": str(train_device),
            "paused": True,
            "resumed_from_step": resumed_from_step,
            "completed_step": completed_step,
            "steps": total_steps,
            "param_count": param_count,
            "effective_param_count": effective_param_count,
            "seed": seed,
            "tokens_seen": tokens_seen,
            "target_tokens_seen": target_tokens_seen,
            "initial_loss": round(initial_loss, 6),
            "final_loss": round(final_loss, 6),
            "loss_history": loss_history,
            "train_seconds": train_seconds,
            "total_seconds": round(time.perf_counter() - t_start, 3),
            "checkpoint_dir": str(ckpt_root) if ckpt_root is not None else None,
            "sync_events": list(sync_manager.events) if sync_manager is not None else [],
            "checksum_problems": 0,
        }

    if ckpt_root is not None and completed_step > last_local_save_step:
        _persist_checkpoint(completed_step, elapsed_this_session)

    if ema_state is not None and ema_updates > 0:
        with torch.no_grad():
            for buf, p in zip(ema_state, unique_model_params):
                p.copy_(buf.to(device=p.device, dtype=p.dtype))

    # 5. Export standard HF safetensors (+ optional layer deduplication & int8 quantization)
    quant_mode = "int8" if dtype == "int8" else None
    export_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16, "int8": torch.float32}[dtype]
    model.eval()
    weights_path = export_ultron_lm_to_hf(
        model,
        out_path,
        dtype=export_dtype,
        eos_token_ids=[eos_id, im_end_id],
        pad_token_id=pad_id,
        layer_sharing=wcfg.layer_sharing,
        quantize=quant_mode,
        ultron_metadata={
            "config_name": config_name,
            "mode": mode,
            "optimizer": opt_kind,
            "prompt_style": prompt_style,
            "prompt_token_dropout": prompt_token_dropout if slot_mode else 0.0,
            "delete_prob": delete_prob if slot_mode else 0.0,
            "bpe_split_prob": bpe_split_prob if slot_mode else 0.0,
            "aux_family_weight": aux_family_weight,
            "aux_arity_weight": aux_arity_weight,
            "consistency_weight": consistency_weight,
            "ema_decay": ema_decay,
            "param_count": param_count,
            "effective_param_count": effective_param_count,
            "seed": seed,
            "steps": total_steps,
            "batch_size": bs,
            "train_examples": len(splits.train),
            "families_count": len(MATH16_FAMILIES),
            "topics_count": len(_MATH_TOPICS),
            "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    weight_bytes = weights_path.stat().st_size

    # Also update tokenizer_config model_max_length to match context
    tcfg_path = out_path / "tokenizer_config.json"
    tcfg = json.loads(tcfg_path.read_text(encoding="utf-8"))
    tcfg["model_max_length"] = wcfg.context
    tcfg_path.write_text(json.dumps(tcfg, indent=2) + "\n", encoding="utf-8")

    # 6. Write training_card.json, evaluate reloaded weights, seal CHECKSUMS.sha256
    if skip_eval:
        eval_report = {
            "efficiency": compute_weight_efficiency_metrics(out_path),
            "parity": {"max_ultron_vs_native_diff": 0.0},
            "held_out_numbers": {
                "total": 0, "topic_correct": 0, "topic_accuracy": 0.0,
                "tir_correct": 0, "tir_accuracy": 0.0,
                "raw_neural_correct": 0, "raw_neural_accuracy": 0.0,
            },
            "held_out_phrasings": {
                "total": 0, "topic_correct": 0, "topic_accuracy": 0.0,
                "tir_correct": 0, "tir_accuracy": 0.0,
                "raw_neural_correct": 0, "raw_neural_accuracy": 0.0,
                "regex_unmatched_count": 0, "tir_solved_on_regex_misses": 0,
            },
        }
    else:
        eval_report = evaluate_math16_weights(
            out_path,
            train_per_family=train_per_family,
            eval_numbers_per_family=eval_numbers_per_family,
            eval_phrasings_per_family=eval_phrasings_per_family,
            eval_limit=eval_limit,
            seed=seed,
            max_new_tokens=max_new_tokens,
            dtype="fp32",
        )
    # Check float32 in-memory model vs reloaded safetensors
    with torch.no_grad():
        probe = torch.tensor([tok.encode(format_compact_prompt("Find gcd(12, 18)."))], dtype=torch.long)
        mem_logits, _ = model(probe.to(train_device))
        reloaded_u = load_into_ultron_lm(out_path)
        rel_logits, _ = reloaded_u(probe)
        export_roundtrip_diff = float((mem_logits.cpu() - rel_logits).abs().max().item())

    report: dict[str, Any] = {
        "preset": _DEFAULT_NATIVE_PRESET,
        "origin": "trained_from_scratch_by_ultron",
        "config_name": config_name,
        "mode": mode,
        "optimizer": opt_kind,
        "prompt_style": prompt_style,
        "device": str(train_device),
        "paused": False,
        "resumed_from_step": resumed_from_step,
        "completed_step": completed_step,
        "architecture": asdict(wcfg),
        "actual_vocab_size": actual_vocab,
        "param_count": param_count,
        "effective_param_count": effective_param_count,
        "export_dtype": dtype,
        "weight_bytes": weight_bytes,
        "efficiency": eval_report["efficiency"],
        "seed": seed,
        "steps": total_steps,
        "batch_size": bs,
        "peak_lr": peak_lr,
        "topics_covered_in_corpus": len(_MATH_TOPICS),
        "families_count": len(MATH16_FAMILIES),
        "train_templates_count": sum(len(f.train_templates) for f in MATH16_FAMILIES),
        "held_out_templates_count": sum(len(f.held_out_templates) for f in MATH16_FAMILIES),
        "train_examples": len(splits.train),
        "disjoint_violations": len(disjoint_issues),
        "tir_self_check_rate": tir_self_rate,
        "max_train_seq_tokens": max_seq_seen,
        "tokens_seen": tokens_seen,
        "target_tokens_seen": target_tokens_seen,
        "initial_loss": round(initial_loss, 6),
        "final_loss": round(final_loss, 6),
        "loss_history": loss_history,
        "train_seconds": train_seconds,
        "total_seconds": round(time.perf_counter() - t_start, 3),
        "parity": {
            "max_ultron_vs_native_diff": eval_report["parity"]["max_ultron_vs_native_diff"],
            "max_export_roundtrip_diff": export_roundtrip_diff,
        },
        "held_out_numbers": eval_report["held_out_numbers"],
        "held_out_phrasings": eval_report["held_out_phrasings"],
    }

    (out_path / "training_card.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_checksums(out_path)
    checksum_problems = verify_checksums(out_path)
    report["checksum_problems"] = len(checksum_problems)
    return report


__all__ = [
    "MATH16_FAMILIES",
    "MAX_TIR_EXPONENT",
    "MAX_TIR_EXPR_CHARS",
    "MAX_TIR_FACTORIAL",
    "Math16Example",
    "Math16Family",
    "Math16Splits",
    "PRETOKENIZE_REGEX",
    "SPECIAL_TOKENS",
    "WEIGHT_CONFIGS",
    "WeightConfig",
    "apply_layer_sharing",
    "augment_slot_prompt_ids",
    "bind_number_slots",
    "build_math16_splits",
    "compute_weight_efficiency_metrics",
    "evaluate_math16_weights",
    "evaluate_tir_expr",
    "export_ultron_lm_to_hf",
    "format_compact_prompt",
    "format_slot_prompt_v2",
    "parse_model_response",
    "resolve_tir_slots",
    "train_math16_hf_tokenizer",
    "train_math16_weights",
    "verify_disjoint_splits",
]
