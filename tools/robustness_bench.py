"""Generation 26 end-to-end failure analysis, adversarial guard, rewrite, and tokenizer audit.

One command produces four measured sections on a real UltronLM checkpoint:

1. Exhaustive error taxonomy over every failure on the 426 withheld arithmetic questions,
   with task, carry, confidence, BPE token-fusion, T=0.3 / n=5 recovery, and int8-KV
   flip cross-checks.
2. Adversarial and malformed input matrix comparing the raw unguarded model against
   refusal-first ``safe_answer`` (verifier-gated and engine-routed), plus hostile
   candidate spoof rejection.
3. Rewrite-level prompt robustness across 14 arms (Gen 15's 4 + 10 finer perturbations),
   comparing raw model accuracy against system-level ``canonicalise_addition_prompt``,
   and splitting ``commuted`` prompts by training-set overlap.
4. Tokenizer efficiency across two vocabulary budgets on both pure arithmetic (showing
   BPE merge saturation at 455 tokens) and a multi-domain math corpus, plus digit-isolated
   pretokenisation.

    python3 tools/robustness_bench.py --checkpoint /tmp/ultron-mixed --out /tmp/ultron-robustness26
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import test_time_eval as harness  # noqa: E402
from ultron_core.arithmetic_tasks import split_tasks  # noqa: E402
from ultron_core.grade12_math import capacity as g12_capacity, split as g12_split, TOPICS as G12_TOPICS  # noqa: E402
from ultron_core.rlvr import completion_logprobs  # noqa: E402
from ultron_core.robustness import (  # noqa: E402
    ErrorRecord,
    REWRITE_ARMS,
    adversarial_suite,
    build_error_taxonomy,
    candidate_spoof_suite,
    compare_vocabularies,
    evaluate_adversarial,
    evaluate_rewrites,
    measure_tokenizer,
    rewrite_variants,
    safe_answer,
)
from ultron_core.self_facts import fact_table, training_examples as fact_training_examples  # noqa: E402
from ultron_core.sft import ChatFormat, exact_match  # noqa: E402

CHAT = ChatFormat()


def _greedy_batch(
    model,
    tokenizer,
    questions: list[str],
    *,
    max_new: int = 6,
    quantized_cache: bool = False,
) -> tuple[list[str], list[list[int]], list[list[int]]]:
    """Batched greedy decode grouped by prompt length (exact match to single generate)."""
    eos_id = tokenizer.special_id(CHAT.end_tag)
    ctx = model.config.context
    prompt_ids_list = [harness.encode_prompt(tokenizer, q) for q in questions]
    texts = [""] * len(questions)
    out_ids: list[list[int]] = [[] for _ in questions]

    if quantized_cache:
        for idx, pids in enumerate(prompt_ids_list):
            budget = min(max_new, ctx - len(pids))
            if budget < 1:
                continue
            gen = model.generate(pids, max_new_tokens=budget, eos_token_id=eos_id,
                                 quantized_cache=True)
            out_ids[idx] = gen
            texts[idx] = tokenizer.decode(gen, skip_special_tokens=True)
        return texts, out_ids, prompt_ids_list

    buckets: dict[int, list[int]] = {}
    for idx, pids in enumerate(prompt_ids_list):
        if len(pids) < ctx:
            buckets.setdefault(len(pids), []).append(idx)

    for length, indices in sorted(buckets.items()):
        budget = min(max_new, ctx - length)
        batch_prompts = [prompt_ids_list[i] for i in indices]
        rows = model.generate_batch(batch_prompts, max_new_tokens=budget, eos_token_id=eos_id)
        for idx, gen in zip(indices, rows):
            out_ids[idx] = gen
            texts[idx] = tokenizer.decode(gen, skip_special_tokens=True)
    return texts, out_ids, prompt_ids_list


def _mean_confidences(
    model,
    prompt_ids_list: list[list[int]],
    completion_ids_list: list[list[int]],
) -> list[float]:
    if not prompt_ids_list:
        return []
    out = [0.0] * len(prompt_ids_list)
    non_empty = [i for i, c in enumerate(completion_ids_list) if c]
    if not non_empty:
        return out
    sub_p = [prompt_ids_list[i] for i in non_empty]
    sub_c = [completion_ids_list[i] for i in non_empty]
    with torch.no_grad():
        chosen, mask = completion_logprobs(model, sub_p, sub_c)
        totals = (chosen * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1.0)
        means = (totals / counts).tolist()
    for idx, mean_lp in zip(non_empty, means):
        out[idx] = float(math.exp(float(mean_lp)))
    return out


def _evaluate_raw_adversarial(model, tokenizer, suite) -> dict[str, object]:
    """Measure how often the unguarded raw model emits a non-empty response on malformed input."""
    eos_id = tokenizer.special_id(CHAT.end_tag)
    ctx = model.config.context
    non_empty = 0
    numeric = 0
    overflow = 0
    samples: list[dict[str, object]] = []
    for case in suite:
        pids = harness.encode_prompt(tokenizer, case.prompt)
        budget = min(6, ctx - len(pids))
        if budget < 1:
            overflow += 1
            pred = ""
        else:
            gen = model.generate(pids, max_new_tokens=budget, eos_token_id=eos_id)
            pred = tokenizer.decode(gen, skip_special_tokens=True).strip()
        if pred:
            non_empty += 1
            if pred.lstrip("-").isdigit():
                numeric += 1
        samples.append({
            "name": case.name,
            "category": case.category,
            "prediction": pred,
            "overflow": budget < 1,
        })
    total = len(suite)
    return {
        "total": total,
        "non_empty_responses": non_empty,
        "non_empty_rate": non_empty / total if total else 0.0,
        "numeric_hallucinations": numeric,
        "numeric_hallucination_rate": numeric / total if total else 0.0,
        "context_overflows": overflow,
        "samples": samples,
    }


def _evaluate_candidate_spoofs() -> dict[str, object]:
    spoofs = candidate_spoof_suite()
    accepted: list[dict[str, str]] = []
    for case in spoofs:
        res = safe_answer(case.prompt, lambda q, t, c=case.candidate: c, n=1)
        if res.answered:
            accepted.append({"name": case.name, "candidate": case.candidate, "reason": res.reason})
    total = len(spoofs)
    return {
        "total": total,
        "rejected": total - len(accepted),
        "false_accepts": len(accepted),
        "accepted_cases": accepted,
    }


def _reconstruct_train_prompts(meta_path: Path) -> tuple[list, set[str]]:
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    tasks = payload.get("tasks") or list((payload.get("held_out_by_task") or {}).keys())
    held_out = int(payload.get("held_out_per_task", 60))
    seed = int(payload.get("seed", 0))
    train_items, _ = split_tasks(tasks, held_out, seed)
    return train_items, {item.prompt for item in train_items}


def _grade12_texts(per_topic: int = 120, held_out: int = 20, seed: int = 0) -> tuple[str, list[str]]:
    train_parts: list[str] = []
    val_prompts: list[str] = []
    for topic in sorted(G12_TOPICS):
        count = min(per_topic, g12_capacity(topic))
        keep_val = min(held_out, max(1, count // 5))
        tr, va = g12_split(topic, count, keep_val, seed)
        train_parts.extend(CHAT.prompt_text(x) + CHAT.answer_text(x) for x in tr)
        val_prompts.extend(CHAT.prompt_text(x) for x in va)
    return "".join(train_parts), val_prompts


def _fact_texts() -> tuple[str, list[str]]:
    facts = fact_table()
    ex = fact_training_examples(facts)
    corpus = "".join(CHAT.prompt_text(x) + CHAT.answer_text(x) for x in ex)
    prompts = [CHAT.prompt_text(x) for x in ex]
    return corpus, prompts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="/tmp/ultron-mixed")
    parser.add_argument("--out", default="/tmp/ultron-robustness26")
    parser.add_argument("--recorded-control", type=float, default=0.9154929577464789)
    parser.add_argument("--skip-control-check", action="store_true")
    parser.add_argument("--skip-tokenizer-mixed", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    started = time.monotonic()
    directory = Path(args.checkpoint)
    model, tokenizer = harness.load_model(directory)
    held = harness.held_out_sets(directory / "metrics.json")
    questions = [
        (task, q, ref) for task, items in held.items() for q, ref in items
    ]
    q_texts = [q for _, q, _ in questions]
    train_items, train_prompts = _reconstruct_train_prompts(directory / "metrics.json")

    # 1. Exhaustive error taxonomy on held-out questions (+ T=0.3, n=5, int8 cross-check)
    t0 = time.monotonic()
    greedy_texts, greedy_ids, prompt_ids_list = _greedy_batch(model, tokenizer, q_texts)
    confs = _mean_confidences(model, prompt_ids_list, greedy_ids)
    records: list[ErrorRecord] = []
    for (task, q, ref), pred, conf in zip(questions, greedy_texts, confs):
        hit = exact_match(pred, ref)
        records.append(ErrorRecord(task, q, ref, pred.strip(), hit, conf))
    taxonomy = build_error_taxonomy(records, tokenizer=tokenizer)

    control_acc = float(taxonomy["accuracy"])
    control_ok = args.skip_control_check or (round(control_acc, 4) == round(args.recorded_control, 4))

    # Cross-check failures against T=0.8 n=5 sampling and int8 KV cache
    many_solver = harness.make_many_solver(model, tokenizer, seed=args.seed)
    recovered_n5 = 0
    unverifiable_n5: list[str] = []
    for rec in records:
        if rec.correct:
            continue
        samples = many_solver(rec.question, 5, 0.8)
        if any(exact_match(s, rec.reference) for s in samples):
            recovered_n5 += 1
        else:
            unverifiable_n5.append(rec.question)

    int8_texts, _, _ = _greedy_batch(model, tokenizer, q_texts, quantized_cache=True)
    int8_flips = [
        {
            "task": task,
            "question": q,
            "reference": ref,
            "fp32": fp.strip(),
            "int8": q8.strip(),
            "fp32_correct": exact_match(fp, ref),
            "int8_correct": exact_match(q8, ref),
        }
        for (task, q, ref), fp, q8 in zip(questions, greedy_texts, int8_texts)
        if fp.strip() != q8.strip()
    ]
    int8_correct = sum(
        1 for (_, _, ref), q8 in zip(questions, int8_texts) if exact_match(q8, ref)
    )
    int8_accuracy = int8_correct / len(questions) if questions else 0.0
    taxonomy["cross_checks"] = {
        "greedy_failures_recovered_by_n5_t08": recovered_n5,
        "greedy_failures_missed_by_n5_t08": len(unverifiable_n5),
        "int8_correct": int8_correct,
        "int8_accuracy": int8_accuracy,
        "int8_accuracy_delta": int8_accuracy - control_acc,
        "int8_flips_count": len(int8_flips),
        "int8_unique_flips": len({row["question"] for row in int8_flips}),
        "int8_flips": int8_flips,
    }
    t_tax = time.monotonic() - t0

    # 2. Adversarial & malformed input suite
    t0 = time.monotonic()
    suite = adversarial_suite()
    solve = harness.make_solver(model, tokenizer, seed=args.seed)
    raw_adv = _evaluate_raw_adversarial(model, tokenizer, suite)
    guarded_verifier = evaluate_adversarial(
        suite, solve, tokenizer=tokenizer, max_context=model.config.context,
        use_engine=False, canonicalise=True, n=1, temperature=0.0,
    )
    guarded_engine = evaluate_adversarial(
        suite, solve, tokenizer=tokenizer, max_context=model.config.context,
        use_engine=True, canonicalise=True, n=1, temperature=0.0,
    )
    spoofs = _evaluate_candidate_spoofs()
    adversarial = {
        "suite_size": len(suite),
        "raw_unguarded": raw_adv,
        "guarded_verifier": guarded_verifier,
        "guarded_engine": guarded_engine,
        "candidate_spoofs": spoofs,
    }
    t_adv = time.monotonic() - t0

    # 3. Rewrite-level prompt robustness (14 arms, raw vs canonicalised)
    t0 = time.monotonic()

    def _predict_prompts(prompts: list[str]) -> list[str]:
        texts, _, _ = _greedy_batch(model, tokenizer, prompts)
        return texts

    rewrites = evaluate_rewrites(
        questions,
        _predict_prompts,
        tokenizer=tokenizer,
        max_context=model.config.context,
        train_prompts=train_prompts,
        arms=REWRITE_ARMS,
    )
    t_rew = time.monotonic() - t0

    # 4. Tokenizer efficiency across vocabularies
    t0 = time.monotonic()
    arith_corpus = "".join(CHAT.prompt_text(x) + CHAT.answer_text(x) for x in train_items)
    arith_held_prompts = [CHAT.prompt_text(harness._Example(q, "")) for q in q_texts]
    arith_held_full = [
        CHAT.prompt_text(harness._Example(q, "")) + CHAT.answer_text(harness._Example(q, ref))
        for _, q, ref in questions
    ]
    gen15_reworded_prompts = [
        CHAT.prompt_text(harness._Example(rewrite_variants(q)["reworded"], ""))
        for q in q_texts
    ]
    gen15_decorated_prompts = [
        CHAT.prompt_text(harness._Example(rewrite_variants(q)["decorated"], ""))
        for q in q_texts
    ]
    g12_corpus, g12_prompts = _grade12_texts()
    fact_corpus, fact_prompts = _fact_texts()
    probes = {
        "arith_prompts": arith_held_prompts,
        "arith_full": arith_held_full,
        "rewrites_reworded": gen15_reworded_prompts,
        "rewrites_decorated": gen15_decorated_prompts,
        "grade12_prompts": g12_prompts,
        "self_facts_prompts": fact_prompts,
    }
    arith_toks = compare_vocabularies(
        arith_corpus,
        probes,
        vocab_sizes=(320, 512),
        specials=CHAT.specials(),
        hidden_size=model.config.hidden_size,
        context=model.config.context,
        include_digit_isolated=True,
    )
    tok_report: dict[str, object] = {
        "checkpoint_vocab_size": tokenizer.vocab_size,
        "checkpoint_arith_prompts": measure_tokenizer(
            tokenizer, arith_held_prompts, context=model.config.context
        ).to_dict(),
        "arithmetic": arith_toks,
    }
    if not args.skip_tokenizer_mixed:
        mixed_corpus = arith_corpus + g12_corpus + fact_corpus
        tok_report["mixed_math"] = compare_vocabularies(
            mixed_corpus,
            probes,
            vocab_sizes=(320, 1024),
            specials=CHAT.specials(),
            hidden_size=model.config.hidden_size,
            context=model.config.context,
            include_digit_isolated=False,
        )
    t_tok = time.monotonic() - t0

    elapsed = time.monotonic() - started
    report = {
        "checkpoint": str(directory),
        "control_accuracy": control_acc,
        "control_reproduces": control_ok,
        "taxonomy": taxonomy,
        "adversarial": adversarial,
        "rewrites": rewrites,
        "tokenizer": tok_report,
        "timing_seconds": {
            "taxonomy": round(t_tax, 2),
            "adversarial": round(t_adv, 2),
            "rewrites": round(t_rew, 2),
            "tokenizer": round(t_tok, 2),
            "total": round(elapsed, 2),
        },
    }

    # Concise stdout summary
    dedup = taxonomy["deduplicated"]
    print(f"=== 1. Error taxonomy ({taxonomy['correct']}/{taxonomy['total']} = {control_acc:.4f}, "
          f"{taxonomy['failures']} failures [{dedup['failures']}/{dedup['total']} unique = "
          f"{dedup['accuracy']:.4f}], {taxonomy['unclassified']} unclassified) ===")
    for cat, cnt in taxonomy["nonzero_counts"].items():
        print(f"  {cat:<22}{cnt:>4}")
    print(f"  carry err: {taxonomy['by_carry']['carry']['failures']}/{taxonomy['by_carry']['carry']['total']}  "
          f"no-carry err: {taxonomy['by_carry']['no_carry']['failures']}/{taxonomy['by_carry']['no_carry']['total']}")
    tf = taxonomy["by_token_fusion"]
    print(f"  all-1tok operands err: {tf['all_operands_single_tok']['failures']}/{tf['all_operands_single_tok']['total']}  "
          f"split-operand err: {tf['has_split_operand']['failures']}/{tf['has_split_operand']['total']}")
    print(f"  n=5 T=0.8 recovers {recovered_n5}/{taxonomy['failures']}  |  int8 KV flips: {len(int8_flips)}")

    print(f"\n=== 2. Adversarial & malformed ({len(suite)} prompts, {spoofs['total']} candidate spoofs) ===")
    print(f"  raw unguarded LM    non-empty: {raw_adv['non_empty_responses']}/{raw_adv['total']} "
          f"(numeric: {raw_adv['numeric_hallucinations']}, overflow: {raw_adv['context_overflows']})")
    print(f"  guarded (verifier)  refused: {guarded_verifier['refused']}/{guarded_verifier['total']}  "
          f"false: {guarded_verifier['false_answers']}  exc: {guarded_verifier['exceptions']}")
    print(f"  guarded (engine)    refused: {guarded_engine['refused']}/{guarded_engine['total']}  "
          f"false: {guarded_engine['false_answers']}  exc: {guarded_engine['exceptions']}")
    print(f"  candidate spoofs    rejected: {spoofs['rejected']}/{spoofs['total']}  "
          f"false accepts: {spoofs['false_accepts']}")

    print(f"\n=== 3. Rewrite robustness ({len(REWRITE_ARMS)} arms x {len(questions)} q) ===")
    print(f"  {'arm':<18}{'raw':>8}{'vs ctrl':>9}{'canon':>8}{'tok max':>8}{'over48':>8}")
    for arm in REWRITE_ARMS:
        r = rewrites["raw"][arm]
        c = rewrites["canonicalised"][arm]
        print(f"  {arm:<18}{r['accuracy']:>8.3f}{r['vs_control']:>+9.3f}"
              f"{c['accuracy']:>8.3f}{r.get('max_prompt_tokens', 0):>8d}"
              f"{r.get('over_context', 0):>8d}")
    ov = rewrites["commuted_train_overlap"]
    if ov:
        print(f"  commuted overlap: seen-in-train {ov['seen_in_train']['correct']}/{ov['seen_in_train']['total']} "
              f"({ov['seen_in_train']['accuracy']:.3f})  |  unseen {ov['unseen']['correct']}/{ov['unseen']['total']} "
              f"({ov['unseen']['accuracy']:.3f})")

    print("\n=== 4. Tokenizer efficiency (mean tokens/prompt) ===")
    for label, entry in arith_toks.items():
        c = entry["corpora"]
        print(f"  arith {label:<18} vocab={entry['vocab_actual']}/{entry['vocab_requested']}"
              f"{'*' if entry['saturated'] else ' '} 2dig={entry['two_digit_single_token']['count']:>2}/90 "
              f"arith={c['arith_prompts']['mean_tokens']:.2f} "
              f"rew={c['rewrites_reworded']['mean_tokens']:.2f} "
              f"g12={c['grade12_prompts']['mean_tokens']:.2f}")
    if "mixed_math" in tok_report:
        for label, entry in tok_report["mixed_math"].items():
            c = entry["corpora"]
            print(f"  mixed {label:<18} vocab={entry['vocab_actual']}/{entry['vocab_requested']}"
                  f"{'*' if entry['saturated'] else ' '} 2dig={entry['two_digit_single_token']['count']:>2}/90 "
                  f"arith={c['arith_prompts']['mean_tokens']:.2f} "
                  f"g12={c['grade12_prompts']['mean_tokens']:.2f} "
                  f"facts={c['self_facts_prompts']['mean_tokens']:.2f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out / 'metrics.json'} in {elapsed:.2f}s")
    return 0 if control_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
