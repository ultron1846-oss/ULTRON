"""Tests for the Generation 25 real-model serving stack and learned reranker.

Every invariant that makes a serving benchmark trustworthy is pinned here before timing
anything: cached prefixes never leak mutations, continuous batching emits the same tokens
as single-sequence greedy decoding, int8 prefix + slot caches actually shrink live bytes,
skewed workloads achieve strictly higher slot utilisation than wave batching, and the
learned reranker refuses single-class fits instead of inventing weights.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from tools import serving_bench  # noqa: E402
from ultron_core.bpe import train_bpe  # noqa: E402
from ultron_core.lm import LMConfig, UltronLM  # noqa: E402
from ultron_core.serving_engine import (  # noqa: E402
    FEATURE_NAMES,
    CandidateReranker,
    ContinuousBatchServer,
    PrefixCacheStore,
    ServeRequest,
    ServingError,
    batch_all_serve,
    candidate_features,
    latency_summary,
    percentile,
    wave_serve,
)
from ultron_core.sft import ChatFormat  # noqa: E402


def tiny_model(context: int = 32, seed: int = 7) -> UltronLM:
    cfg = LMConfig(vocab_size=64, hidden_size=32, num_layers=2, num_heads=4,
                   num_kv_heads=1, context=context)
    model = UltronLM(cfg, seed=seed)
    model.eval()
    return model


class PrefixCacheStoreTests(unittest.TestCase):
    def test_hit_miss_lru_eviction_and_isolation(self):
        model = tiny_model()
        store = PrefixCacheStore(max_entries=2, quantized=False)
        c1, hit1 = store.lookup_copy(model, [1, 2, 3])
        self.assertFalse(hit1)
        self.assertEqual((store.hits, store.misses, store.evictions), (0, 1, 0))

        # Mutate caller's copy and confirm stored cache is untouched.
        c1[0].length = 0
        c2, hit2 = store.lookup_copy(model, [1, 2, 3])
        self.assertTrue(hit2)
        self.assertEqual(c2[0].length, 3)

        # Insert two more distinct prefixes; [4, 5] should be evicted after [1, 2, 3] is touched.
        store.lookup_copy(model, [4, 5])
        store.lookup_copy(model, [1, 2, 3])  # refresh MRU
        store.lookup_copy(model, [6, 7, 8, 9])
        self.assertEqual(store.evictions, 1)
        _, hit_kept = store.lookup_copy(model, [1, 2, 3])
        _, hit_evicted = store.lookup_copy(model, [4, 5])
        self.assertTrue(hit_kept)
        self.assertFalse(hit_evicted)

    def test_quantized_store_uses_fewer_bytes_than_float32(self):
        model = tiny_model()
        fp = PrefixCacheStore(max_entries=4, quantized=False)
        q = PrefixCacheStore(max_entries=4, quantized=True)
        fp.lookup_copy(model, [3, 4, 5, 6, 7, 8])
        q.lookup_copy(model, [3, 4, 5, 6, 7, 8])
        self.assertLess(q.bytes_stored(), fp.bytes_stored())

    def test_rejects_invalid_capacity_and_empty_prefix(self):
        with self.assertRaises(ServingError):
            PrefixCacheStore(max_entries=0)
        store = PrefixCacheStore(max_entries=2)
        with self.assertRaises(ServingError):
            store.lookup_copy(tiny_model(), [])


class ContinuousBatchServerTests(unittest.TestCase):
    def test_matches_greedy_across_mixed_lengths_budgets_and_arrivals(self):
        model = tiny_model(context=32, seed=11)
        requests = [
            ServeRequest(request_id=3, prompt_ids=(2, 3, 4), max_new_tokens=5, arrival_step=0),
            ServeRequest(request_id=0, prompt_ids=(5, 6, 7), max_new_tokens=2, arrival_step=0),
            ServeRequest(request_id=2, prompt_ids=(8, 9, 10, 11, 12), max_new_tokens=4, arrival_step=1),
            ServeRequest(request_id=1, prompt_ids=(13, 14, 15), max_new_tokens=5, arrival_step=0),
            ServeRequest(request_id=4, prompt_ids=(16, 17), max_new_tokens=3, arrival_step=2),
            ServeRequest(request_id=5, prompt_ids=(18, 19, 20), max_new_tokens=1, arrival_step=0),
        ]
        server = ContinuousBatchServer(model, max_batch_size=3)
        results, summary = server.serve(requests)
        self.assertEqual([r.request_id for r in results], [0, 1, 2, 3, 4, 5])
        self.assertGreater(summary["batched_prefill_calls"], 0)
        self.assertGreater(summary["batched_decode_calls"], 0)
        for req in sorted(requests, key=lambda r: r.request_id):
            expected = tuple(model.generate(list(req.prompt_ids), max_new_tokens=req.max_new_tokens))
            actual = results[req.request_id].output_tokens
            self.assertEqual(actual, expected, f"mismatch on request {req.request_id}")

        batch_res, _ = batch_all_serve(model, requests)
        wave_res, _ = wave_serve(model, requests, max_batch_size=3)
        for i in range(len(requests)):
            self.assertEqual(batch_res[i].output_tokens, results[i].output_tokens)
            self.assertEqual(wave_res[i].output_tokens, results[i].output_tokens)

    def test_eos_stops_generation_and_frees_slot(self):
        model = tiny_model(context=24, seed=3)
        prompt = [4, 5, 6]
        full = model.generate(prompt, max_new_tokens=6)
        # Pick a token that appears after index 0 if possible; always compare against first match.
        stop_tok = next((t for t in full[1:] if t != full[0]), full[0])
        expected = tuple(model.generate(prompt, max_new_tokens=6, eos_token_id=stop_tok))
        req = ServeRequest(request_id=0, prompt_ids=tuple(prompt),
                           max_new_tokens=6, eos_token_id=stop_tok)
        results, _ = ContinuousBatchServer(model, max_batch_size=2).serve([req])
        self.assertEqual(results[0].output_tokens, expected)
        self.assertLessEqual(len(results[0].output_tokens), len(full))

    def test_shared_prefix_cache_fp32_and_int8(self):
        model = tiny_model(context=32, seed=19)
        prefix = (1, 2, 3, 4, 5, 6)
        requests = [
            ServeRequest(request_id=i, prefix_ids=prefix,
                         prompt_ids=(10 + i, 20 + i, 30 + i), max_new_tokens=4)
            for i in range(6)
        ]
        fp_store = PrefixCacheStore(max_entries=4, quantized=False)
        fp_server = ContinuousBatchServer(model, max_batch_size=3, prefix_cache=fp_store)
        fp_res, fp_sum = fp_server.serve(requests)
        self.assertEqual(fp_sum["prefix_misses"], 1)
        self.assertEqual(fp_sum["prefix_hits"], 5)

        uncached_res, _ = ContinuousBatchServer(model, max_batch_size=3).serve(requests)
        for a, b in zip(fp_res, uncached_res):
            self.assertEqual(a.output_tokens, b.output_tokens)

        q_store = PrefixCacheStore(max_entries=4, quantized=True)
        q_server = ContinuousBatchServer(model, max_batch_size=3, prefix_cache=q_store,
                                         quantized_cache=True)
        q_res, q_sum = q_server.serve(requests)
        self.assertEqual(q_sum["prefix_misses"], 1)
        self.assertEqual(q_sum["prefix_hits"], 5)
        self.assertLess(q_sum["peak_cache_bytes"], fp_sum["peak_cache_bytes"])
        self.assertLess(q_sum["prefix_cached_bytes"], fp_sum["prefix_cached_bytes"])
        q_pref = model.prefill(list(prefix), quantized_cache=True)
        for req, res in zip(requests, q_res):
            expected = tuple(model.generate(list(req.prompt_ids), max_new_tokens=4,
                                            prefix_caches=q_pref))
            self.assertEqual(res.output_tokens, expected)

    def test_skewed_workload_beats_wave_slot_utilisation(self):
        model = tiny_model(context=32, seed=2)
        requests = [
            ServeRequest(request_id=i, prompt_ids=(3, 4, 5),
                         max_new_tokens=16 if i % 4 == 0 else 2)
            for i in range(12)
        ]
        cont_res, cont_sum = ContinuousBatchServer(model, max_batch_size=4).serve(requests)
        wave_res, wave_sum = wave_serve(model, requests, max_batch_size=4)
        self.assertGreater(cont_sum["slot_utilisation"], wave_sum["slot_utilisation"])
        self.assertLess(cont_res[1].finished_step, cont_res[0].finished_step)
        for a, b in zip(cont_res, wave_res):
            self.assertEqual(a.output_tokens, b.output_tokens)

    def test_rejects_mismatched_quant_cache_and_context_overflow(self):
        model = tiny_model(context=12)
        with self.assertRaises(ServingError):
            ContinuousBatchServer(model, prefix_cache=PrefixCacheStore(quantized=True),
                                  quantized_cache=False)
        server = ContinuousBatchServer(model)
        with self.assertRaises(ServingError):
            server.serve([ServeRequest(request_id=0, prefix_ids=(1, 2, 3, 4),
                                       prompt_ids=(5, 6, 7, 8), max_new_tokens=5)])
        with self.assertRaises(ServingError):
            server.serve([])


class MetricsAndRerankerTests(unittest.TestCase):
    def test_percentile_exact_and_bounds_checked(self):
        self.assertAlmostEqual(percentile([10.0, 20.0, 30.0, 40.0], 50.0), 25.0)
        self.assertAlmostEqual(percentile([10.0, 20.0, 30.0, 40.0], 0.0), 10.0)
        self.assertAlmostEqual(percentile([10.0, 20.0, 30.0, 40.0], 100.0), 40.0)
        self.assertAlmostEqual(percentile([5.0], 95.0), 5.0)
        with self.assertRaises(ServingError):
            percentile([], 50.0)
        with self.assertRaises(ServingError):
            percentile([1.0], 101.0)

    def test_candidate_features_and_reranker_fit_roundtrip(self):
        feats = candidate_features(
            texts=["42", "42.", "99", ""],
            token_ids=[[1, 2, 9], [1, 2, 3, 9], [4, 5], []],
            token_logprobs=[[-0.1, -0.1, -0.05], [-0.2, -0.2, -0.3, -0.1], [-1.5, -1.2], []],
            eos_token_id=9,
            greedy_index=0,
        )
        self.assertEqual(len(feats), 4)
        for row in feats:
            self.assertEqual(len(row), len(FEATURE_NAMES))
        # "42" and "42." normalise to the same answer -> vote_fraction = 2/4 = 0.5
        vote_idx = FEATURE_NAMES.index("vote_fraction")
        self.assertAlmostEqual(feats[0][vote_idx], 0.5)
        self.assertAlmostEqual(feats[1][vote_idx], 0.5)
        self.assertAlmostEqual(feats[2][vote_idx], 0.25)

        # Separable synthetic dataset: high vote_fraction & high mean_logprob are correct.
        rows = [
            [-0.05, -0.10, -0.05, 0.0, 0.8, 1.0, 1.0, 1.0, 1.0],
            [-0.08, -0.16, -0.10, 0.0, 0.6, 0.0, 1.0, 1.0, 1.0],
            [-1.40, -2.80, -2.00, -1.3, 0.2, 0.0, 0.0, 1.0, 1.2],
            [-1.80, -3.60, -2.40, -1.7, 0.2, 0.0, 0.0, 0.0, 0.8],
        ] * 4
        labels = [1, 1, 0, 0] * 4
        r1 = CandidateReranker.fit(rows, labels, steps=200, lr=0.2, l2=1e-2)
        r2 = CandidateReranker.fit(rows, labels, steps=200, lr=0.2, l2=1e-2)
        self.assertEqual(r1.weights, r2.weights)
        self.assertEqual(r1.bias, r2.bias)

        restored = CandidateReranker.from_dict(r1.to_dict())
        idx, text, score = restored.choose(["bad", "good"], [rows[2], rows[0]])
        self.assertEqual(idx, 1)
        self.assertEqual(text, "good")
        self.assertGreater(score, 0.5)

        # Exact tie breaks on lowest index.
        tie_idx, tie_text, _ = restored.choose(["first", "second"], [rows[0], rows[0]])
        self.assertEqual((tie_idx, tie_text), (0, "first"))

    def test_reranker_refuses_single_class_and_bad_inputs(self):
        row = [0.0] * len(FEATURE_NAMES)
        with self.assertRaises(ServingError):
            CandidateReranker.fit([row, row], [1, 1])
        with self.assertRaises(ServingError):
            CandidateReranker.fit([row, row], [0, 0])
        with self.assertRaises(ServingError):
            CandidateReranker.fit([], [])
        with self.assertRaises(ServingError):
            CandidateReranker.fit([row], [0, 1])
        with self.assertRaises(ServingError):
            CandidateReranker.fit([row, row], [0, 2])
        with self.assertRaises(ServingError):
            latency_summary([], 1.0)


class ServingBenchCliTests(unittest.TestCase):
    def test_cli_runs_end_to_end_on_tiny_checkpoint(self):
        chat = ChatFormat()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            out = Path(tmp) / "out"
            ckpt.mkdir()
            tok = train_bpe(
                "Answer in numbers. What is 1 + 2? 3 What is 4 + 5? 9 What is 2 + 3? 5 ",
                vocab_size=280, specials=chat.specials(),
            )
            tok.save(ckpt / "tokenizer.json")
            cfg = LMConfig(vocab_size=tok.vocab_size, context=48, hidden_size=16,
                           num_layers=1, num_heads=2, num_kv_heads=1)
            model = UltronLM(cfg, seed=0)
            torch.save({"model": model.state_dict(), "lm_config": cfg.as_dict()},
                       ckpt / "checkpoint.pt")
            held = [
                {"prompt": f"What is {i} + {j}?", "answer": str(i + j)}
                for i in range(1, 5) for j in range(1, 3)
            ]
            (ckpt / "metrics.json").write_text(json.dumps({
                "held_out_by_task": {"single": held}
            }), encoding="utf-8")

            rc = serving_bench.main([
                "--checkpoint", str(ckpt), "--questions", "8",
                "--skewed-questions", "8", "--batch-size", "4",
                "--samples", "3", "--fit-train", "6",
                "--out", str(out),
            ])
            self.assertEqual(rc, 0)
            report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
            self.assertIn("shared_prefix", report)
            self.assertIn("skewed", report)
            self.assertIn("reranker", report)
            self.assertEqual(report["shared_prefix"]["arms"]["continuous_prefix_fp32"]["identical_to_batch_all"], 8)
            self.assertEqual(report["skewed"]["arms"]["continuous"]["identical_to_batch_all"], 8)
            self.assertGreater(
                report["skewed"]["arms"]["continuous"]["slot_utilisation"],
                report["skewed"]["arms"]["wave"]["slot_utilisation"],
            )


if __name__ == "__main__":
    unittest.main()
