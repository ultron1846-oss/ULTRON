"""End-to-end Generation 25 serving stack benchmark on a real checkpoint.

Measures three things in one command:

1. **Shared-prefix workload** (426 withheld arithmetic questions behind Gen 16's 18-token
   ``SYSTEM_PROMPT``): ``batch_all``, static ``wave``, ``continuous_uncached``,
   ``continuous_prefix_fp32``, and ``continuous_prefix_int8`` (closing Gen 17's open item
   of wiring int8 KV caches into the prefix cache). Reports p50/p95 latency, TTFT,
   tokens/s, live peak cache bytes, int8 compression, and exact answer agreement.
2. **Skewed-length workload** (every 8th request decodes 20 tokens, the rest 3): real
   transformer slot utilisation and tail latency for continuous vs static wave vs batch-all.
3. **Learned candidate reranker** over ``n`` sampled candidates plus greedy (``temp=0.8``):
   fitted strictly on disjoint training prompts *and* measured under 2-fold held-out CV,
   compared against greedy, majority vote, max mean-logprob, and the exact verifier ceiling.

    python3 tools/serving_bench.py --checkpoint /tmp/ultron-mixed --out /tmp/ultron-serving
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import prefix_cache_bench  # noqa: E402
import test_time_eval as harness  # noqa: E402
from ultron_core.arithmetic_tasks import examples as task_examples, final_integer  # noqa: E402
from ultron_core.calibration import CalibrationError, auroc  # noqa: E402
from ultron_core.rlvr import completion_logprobs  # noqa: E402
from ultron_core.serving_engine import (  # noqa: E402
    FEATURE_NAMES,
    CandidateReranker,
    ContinuousBatchServer,
    PrefixCacheStore,
    ServeRequest,
    ServingError,
    batch_all_serve,
    candidate_features,
    wave_serve,
)
from ultron_core.sft import exact_match, normalise_answer  # noqa: E402

TASKS = ("single", "no-carry", "double", "triple")


def _majority_answer(sample_texts: list[str]) -> str:
    keys = [normalise_answer(final_integer(t) or t) for t in sample_texts]
    counts = Counter(keys)
    max_votes = max(counts.values())
    winners = [k for k, c in counts.items() if c == max_votes]

    def sort_key(val: str) -> tuple[int, float | str]:
        try:
            return (0, float(val))
        except ValueError:
            return (1, val)

    return min(winners, key=sort_key)


@torch.no_grad()
def _collect_candidate_groups(
    model,
    tokenizer,
    items: list[tuple[str, str]],
    *,
    n_samples: int,
    temperature: float,
    top_k: int,
    seed: int,
) -> list[dict[str, object]]:
    eos_id = tokenizer.special_id(harness.CHAT.end_tag)
    groups: list[dict[str, object]] = []
    for question, reference in items:
        prompt_ids = harness.encode_prompt(tokenizer, question)
        budget = min(6, model.config.context - len(prompt_ids))
        if budget < 1:
            continue
        gen = torch.Generator().manual_seed(seed * 1_000_003 + len(question) * 7919)
        rows = model.sample_batch(
            prompt_ids,
            n_samples,
            temperature=temperature,
            max_new_tokens=budget,
            top_k=top_k,
            eos_token_id=eos_id,
            generator=gen,
            include_greedy=True,
        )
        lp_tensor, mask_tensor = completion_logprobs(model, [prompt_ids] * len(rows), rows)
        row_lps = [
            [float(lp_tensor[r, c]) for c in range(len(rows[r])) if mask_tensor[r, c] > 0]
            for r in range(len(rows))
        ]
        texts = [tokenizer.decode(r, skip_special_tokens=True) for r in rows]
        feats = candidate_features(texts, rows, row_lps, eos_token_id=eos_id, greedy_index=0)
        labels = [1 if exact_match(final_integer(t) or t, reference) else 0 for t in texts]
        groups.append({
            "question": question,
            "reference": reference,
            "texts": texts,
            "features": feats,
            "labels": labels,
        })
    return groups


def _score_groups(groups: list[dict[str, object]], selector) -> dict[str, object]:
    correct = 0
    for group in groups:
        choice = selector(group)
        if exact_match(final_integer(choice) or choice, group["reference"]):
            correct += 1
    total = len(groups)
    return {"questions": total, "correct": correct, "accuracy": correct / total if total else 0.0}


def _safe_auroc(scores: list[float], labels: list[int]) -> float | None:
    try:
        return auroc(scores, labels)
    except CalibrationError:
        return None


def _run_shared_prefix(model, tokenizer, questions: list[str], batch_size: int) -> dict[str, object]:
    eos_id = tokenizer.special_id(harness.CHAT.end_tag)
    prefix = tuple(prefix_cache_bench.encode_prefix(tokenizer))
    requests: list[ServeRequest] = []
    for idx, question in enumerate(questions):
        prompt = tuple(harness.encode_prompt(tokenizer, question))
        budget = min(6, model.config.context - len(prefix) - len(prompt))
        if budget < 1:
            raise SystemExit(
                f"question {idx} ({len(prompt)} tok) + prefix ({len(prefix)} tok) fills context "
                f"{model.config.context}"
            )
        requests.append(
            ServeRequest(
                request_id=idx,
                prefix_ids=prefix,
                prompt_ids=prompt,
                max_new_tokens=budget,
                eos_token_id=eos_id,
            )
        )

    base_res, base_sum = batch_all_serve(model, requests)
    wave_res, wave_sum = wave_serve(model, requests, max_batch_size=batch_size)
    unc_res, unc_sum = ContinuousBatchServer(model, max_batch_size=batch_size).serve(requests)

    fp_store = PrefixCacheStore(max_entries=8, quantized=False)
    fp_res, fp_sum = ContinuousBatchServer(
        model, max_batch_size=batch_size, prefix_cache=fp_store, quantized_cache=False
    ).serve(requests)

    q_store = PrefixCacheStore(max_entries=8, quantized=True)
    q_res, q_sum = ContinuousBatchServer(
        model, max_batch_size=batch_size, prefix_cache=q_store, quantized_cache=True
    ).serve(requests)

    base_tokens = [r.output_tokens for r in base_res]
    arms = {
        "batch_all": (base_res, base_sum),
        "wave": (wave_res, wave_sum),
        "continuous_uncached": (unc_res, unc_sum),
        "continuous_prefix_fp32": (fp_res, fp_sum),
        "continuous_prefix_int8": (q_res, q_sum),
    }
    report_arms: dict[str, dict[str, object]] = {}
    for name, (res, summary) in arms.items():
        same = sum(1 for a, b in zip(base_tokens, res) if a == b.output_tokens)
        entry = dict(summary)
        entry["identical_to_batch_all"] = same
        entry["agreement_to_batch_all"] = same / len(requests)
        report_arms[name] = entry

    fp_peak = fp_sum["peak_cache_bytes"]
    q_peak = q_sum["peak_cache_bytes"]
    fp_pref = fp_sum["prefix_cached_bytes"]
    q_pref = q_sum["prefix_cached_bytes"]
    return {
        "questions": len(requests),
        "prefix_tokens": len(prefix),
        "batch_size": batch_size,
        "peak_cache_compression_ratio": round(fp_peak / q_peak, 2) if q_peak else 0.0,
        "prefix_cache_compression_ratio": round(fp_pref / q_pref, 2) if q_pref else 0.0,
        "arms": report_arms,
    }


def _run_skewed(
    model, tokenizer, questions: list[str], batch_size: int, *, short_tokens: int = 3,
    long_tokens: int = 20, long_every: int = 8,
) -> dict[str, object]:
    requests: list[ServeRequest] = []
    for idx, question in enumerate(questions):
        prompt = tuple(harness.encode_prompt(tokenizer, question))
        target = long_tokens if idx % long_every == 0 else short_tokens
        budget = min(target, model.config.context - len(prompt))
        requests.append(
            ServeRequest(
                request_id=idx,
                prompt_ids=prompt,
                max_new_tokens=budget,
                eos_token_id=None,  # fixed decode tail to exercise scheduler geometry
            )
        )
    base_res, base_sum = batch_all_serve(model, requests)
    wave_res, wave_sum = wave_serve(model, requests, max_batch_size=batch_size)
    cont_res, cont_sum = ContinuousBatchServer(model, max_batch_size=batch_size).serve(requests)
    base_tokens = [r.output_tokens for r in base_res]
    arms = {}
    for name, (res, summary) in (("batch_all", (base_res, base_sum)),
                                 ("wave", (wave_res, wave_sum)),
                                 ("continuous", (cont_res, cont_sum))):
        same = sum(1 for a, b in zip(base_tokens, res) if a == b.output_tokens)
        entry = dict(summary)
        entry["identical_to_batch_all"] = same
        entry["agreement_to_batch_all"] = same / len(requests)
        arms[name] = entry
    return {
        "questions": len(requests),
        "batch_size": batch_size,
        "short_tokens": short_tokens,
        "long_tokens": long_tokens,
        "long_every": long_every,
        "utilisation_gain_vs_wave": (
            round(cont_sum["slot_utilisation"] / wave_sum["slot_utilisation"], 4)
            if wave_sum["slot_utilisation"] > 0 else 0.0
        ),
        "p50_speedup_vs_wave": (
            round(wave_sum["latency_p50_ms"] / cont_sum["latency_p50_ms"], 4)
            if cont_sum["latency_p50_ms"] > 0 else 0.0
        ),
        "arms": arms,
    }


def _disjoint_train_questions(
    held_prompts: set[str], limit: int
) -> list[tuple[str, str]]:
    queues = [
        [(ex.prompt, ex.answer) for ex in task_examples(task) if ex.prompt not in held_prompts]
        for task in TASKS
    ]
    indices = [0] * len(queues)
    pool: list[tuple[str, str]] = []
    while len(pool) < limit:
        progressed = False
        for i, q in enumerate(queues):
            if indices[i] < len(q) and len(pool) < limit:
                pool.append(q[indices[i]])
                indices[i] += 1
                progressed = True
        if not progressed:
            break
    return pool


def _run_reranker(
    model,
    tokenizer,
    held_pairs: list[tuple[str, str]],
    *,
    n_samples: int,
    temperature: float,
    top_k: int,
    fit_train: int,
    seed: int,
) -> dict[str, object]:
    held_prompts = {q for q, _ in held_pairs}
    held_groups = _collect_candidate_groups(
        model, tokenizer, held_pairs, n_samples=n_samples,
        temperature=temperature, top_k=top_k, seed=seed,
    )
    train_pairs = _disjoint_train_questions(held_prompts, fit_train)
    train_groups = _collect_candidate_groups(
        model, tokenizer, train_pairs, n_samples=n_samples,
        temperature=temperature, top_k=top_k, seed=seed + 17,
    )

    mean_lp_idx = FEATURE_NAMES.index("mean_logprob")
    greedy = _score_groups(held_groups, lambda g: g["texts"][0])
    majority = _score_groups(held_groups, lambda g: _majority_answer(g["texts"][1:]))
    max_lp = _score_groups(
        held_groups,
        lambda g: g["texts"][max(range(len(g["texts"])), key=lambda i: g["features"][i][mean_lp_idx])],
    )
    oracle = _score_groups(
        held_groups,
        lambda g: next((t for t, y in zip(g["texts"], g["labels"]) if y == 1), g["texts"][0]),
    )

    train_rows = [row for g in train_groups for row in g["features"]]
    train_labels = [y for g in train_groups for y in g["labels"]]
    held_rows = [row for g in held_groups for row in g["features"]]
    held_labels = [y for g in held_groups for y in g["labels"]]

    train_fit_report: dict[str, object]
    try:
        reranker = CandidateReranker.fit(train_rows, train_labels, steps=300, lr=0.15, l2=1e-2)
        scored = _score_groups(
            held_groups, lambda g: reranker.choose(g["texts"], g["features"])[1]
        )
        probs = reranker.score(held_rows)
        train_fit_report = {
            "fitted": True,
            "fit_questions": len(train_groups),
            "fit_candidates": len(train_labels),
            "fit_positives": sum(train_labels),
            "fit_negatives": len(train_labels) - sum(train_labels),
            **scored,
            "candidate_auroc": _safe_auroc(probs, held_labels),
            "weights": dict(zip(FEATURE_NAMES, [round(w, 4) for w in reranker.weights])),
            "bias": round(reranker.bias, 4),
        }
    except ServingError as error:
        train_fit_report = {
            "fitted": False,
            "reason": str(error),
            "fit_questions": len(train_groups),
            "fit_candidates": len(train_labels),
            "fit_positives": sum(train_labels),
            "fit_negatives": len(train_labels) - sum(train_labels),
        }

    # 2-fold CV on the held-out set (labelled weaker, matching Gen 14's split convention).
    mid = len(held_groups) // 2
    folds = [(held_groups[:mid], held_groups[mid:]), (held_groups[mid:], held_groups[:mid])]
    cv_correct = 0
    cv_probs: list[float] = []
    cv_labels: list[int] = []
    cv_ok = mid >= 1 and len(held_groups) - mid >= 1
    cv_reason = ""
    if cv_ok:
        for fit_g, eval_g in folds:
            fx = [r for g in fit_g for r in g["features"]]
            fy = [y for g in fit_g for y in g["labels"]]
            try:
                fold_model = CandidateReranker.fit(fx, fy, steps=300, lr=0.15, l2=1e-2)
            except ServingError as error:
                cv_ok = False
                cv_reason = str(error)
                break
            for g in eval_g:
                _, picked, _ = fold_model.choose(g["texts"], g["features"])
                if exact_match(final_integer(picked) or picked, g["reference"]):
                    cv_correct += 1
                cv_probs.extend(fold_model.score(g["features"]))
                cv_labels.extend(g["labels"])

    cv_report: dict[str, object]
    if cv_ok:
        cv_report = {
            "fitted": True,
            "questions": len(held_groups),
            "correct": cv_correct,
            "accuracy": cv_correct / len(held_groups) if held_groups else 0.0,
            "candidate_auroc": _safe_auroc(cv_probs, cv_labels),
        }
    else:
        cv_report = {"fitted": False, "reason": cv_reason or "too few held-out questions"}

    lp_probs = [math.exp(min(0.0, row[mean_lp_idx])) for row in held_rows]
    return {
        "n_samples": n_samples,
        "temperature": temperature,
        "top_k": top_k,
        "held_questions": len(held_groups),
        "held_candidates": len(held_labels),
        "policies": {
            "greedy": greedy,
            "majority_vote": majority,
            "max_mean_logprob": {**max_lp, "candidate_auroc": _safe_auroc(lp_probs, held_labels)},
            "reranker_train_fit": train_fit_report,
            "reranker_cv2": cv_report,
            "oracle_verifier": oracle,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="/tmp/ultron-mixed")
    parser.add_argument("--questions", type=int, default=426)
    parser.add_argument("--skewed-questions", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--fit-train", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", default="/tmp/ultron-serving")
    args = parser.parse_args(argv)

    torch.set_num_threads(args.threads)
    directory = Path(args.checkpoint)
    model, tokenizer = harness.load_model(directory)
    held = harness.held_out_sets(directory / "metrics.json")
    all_pairs = [(q, ref) for items in held.values() for q, ref in items][:args.questions]
    all_questions = [q for q, _ in all_pairs]

    started = time.monotonic()
    shared = _run_shared_prefix(model, tokenizer, all_questions, args.batch_size)
    skewed = _run_skewed(model, tokenizer, all_questions[:args.skewed_questions], args.batch_size)
    reranker = _run_reranker(
        model, tokenizer, all_pairs, n_samples=args.samples,
        temperature=args.temperature, top_k=args.top_k,
        fit_train=args.fit_train, seed=args.seed,
    )
    elapsed = time.monotonic() - started

    print(f"=== Shared-prefix workload ({shared['questions']} q, prefix {shared['prefix_tokens']} tok, B={args.batch_size}) ===")
    print(f"{'arm':<24}{'tok/s':>8}{'p50 ms':>9}{'p95 ms':>9}{'TTFT p50':>10}{'peak B':>10}{'util':>7}{'same':>8}")
    for name, row in shared["arms"].items():
        print(
            f"{name:<24}{row['tokens_per_second']:>8.1f}{row['latency_p50_ms']:>9.1f}"
            f"{row['latency_p95_ms']:>9.1f}{row['ttft_p50_ms']:>10.1f}"
            f"{row['peak_cache_bytes']:>10}{row['slot_utilisation']:>7.3f}"
            f"{row['identical_to_batch_all']:>4}/{shared['questions']}"
        )
    print(
        f"int8 compression: peak {shared['peak_cache_compression_ratio']:.2f}x, "
        f"prefix {shared['prefix_cache_compression_ratio']:.2f}x"
    )

    print(f"\n=== Skewed workload ({skewed['questions']} q, 3 vs 20 tok, B={args.batch_size}) ===")
    print(f"{'arm':<16}{'tok/s':>8}{'p50 ms':>9}{'p95 ms':>9}{'util':>7}{'same':>8}")
    for name, row in skewed["arms"].items():
        print(
            f"{name:<16}{row['tokens_per_second']:>8.1f}{row['latency_p50_ms']:>9.1f}"
            f"{row['latency_p95_ms']:>9.1f}{row['slot_utilisation']:>7.3f}"
            f"{row['identical_to_batch_all']:>4}/{skewed['questions']}"
        )
    print(
        f"continuous vs wave: utilisation {skewed['utilisation_gain_vs_wave']:.2f}x, "
        f"p50 latency {skewed['p50_speedup_vs_wave']:.2f}x"
    )

    print(f"\n=== Learned reranker ({reranker['held_questions']} q, n={args.samples}, T={args.temperature}) ===")
    for name, row in reranker["policies"].items():
        if row.get("fitted") is False:
            print(f"  {name:<22} NOT FITTED ({row['reason']})")
            continue
        extra = ""
        if row.get("candidate_auroc") is not None:
            extra = f"  AUROC {row['candidate_auroc']:.3f}"
        print(f"  {name:<22} {row['accuracy']:.4f} ({row['correct']}/{row['questions']}){extra}")

    report = {
        "checkpoint": str(directory),
        "seconds": round(elapsed, 2),
        "shared_prefix": shared,
        "skewed": skewed,
        "reranker": reranker,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out / 'metrics.json'} in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
