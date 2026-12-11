"""Tests for auto-resumable checkpoint saving, integrity, and cloud/Drive sync."""

from __future__ import annotations

import io
import json
import os
import random
import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from ultron_core.checkpoint_sync import (
    CheckpointIntegrityError,
    CheckpointSyncManager,
    HuggingFaceSyncBackend,
    LocalDirSyncBackend,
    check_resume_equivalence,
    detect_runtime_environment,
    load_resumable_state,
    resolve_hf_token,
    save_resumable_state,
    verify_snapshot_dir,
)
from ultron_core.lm import LMConfig, UltronLM
from ultron_core.math16_weights import apply_layer_sharing, train_math16_weights
from ultron_core.muon import Muon, split_parameters

ROOT = Path(__file__).resolve().parent.parent.parent


class _FakeHTTPResponse:
    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self._buf = io.BytesIO(body)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


class _FakeHubOpener:
    """In-memory mock of Hugging Face Hub create/commit/resolve HTTP endpoints."""

    def __init__(self, expected_token: str) -> None:
        self.expected_token = expected_token
        self.files: dict[str, bytes] = {}
        self.created_repos: list[dict] = []
        self.requests: list[tuple[str, str]] = []

    def open(self, request, timeout=None):  # noqa: ANN001
        import urllib.error

        method = request.get_method()
        url = request.full_url
        self.requests.append((method, url))
        auth = request.get_header("Authorization")
        if auth != f"Bearer {self.expected_token}":
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, io.BytesIO(b"{}"))

        if method == "POST" and url.endswith("/api/repos/create"):
            raw = request.data.read() if hasattr(request.data, "read") else request.data
            payload = json.loads(raw.decode("utf-8"))
            self.created_repos.append(payload)
            owner = payload.get("organization", "")
            name = payload["name"]
            rid = f"{owner}/{name}" if owner else name
            return _FakeHTTPResponse(201, json.dumps({"url": f"https://huggingface.co/{rid}"}).encode("utf-8"))

        if method == "POST" and "/api/models/" in url and "/commit/" in url:
            ctype = request.get_header("Content-type") or request.get_header("Content-Type") or ""
            boundary = ctype.split("boundary=", 1)[1].encode("utf-8")
            raw = request.data.read() if hasattr(request.data, "read") else request.data
            parts = raw.split(b"--" + boundary)
            header_paths: list[str] = []
            file_blobs: list[bytes] = []
            for part in parts:
                if not part or part in (b"--\r\n", b"--"):
                    continue
                if part.startswith(b"\r\n"):
                    part = part[2:]
                if part.endswith(b"\r\n"):
                    part = part[:-2]
                head, _, body = part.partition(b"\r\n\r\n")
                head_s = head.decode("utf-8", errors="replace")
                if 'name="header"' in head_s:
                    for line in body.decode("utf-8").splitlines():
                        if not line.strip():
                            continue
                        obj = json.loads(line)
                        if obj.get("key") == "file":
                            header_paths.append(obj["value"]["path"])
                elif 'name="file"' in head_s:
                    file_blobs.append(body)
            assert len(header_paths) == len(file_blobs), (header_paths, len(file_blobs))
            for rel_path, blob in zip(header_paths, file_blobs):
                self.files[rel_path] = blob
            return _FakeHTTPResponse(200, b'{"commitOid":"abc123"}')

        if method == "GET" and "/resolve/" in url:
            rel_path = url.split("/resolve/", 1)[1].split("/", 1)[1]
            if rel_path not in self.files:
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))
            return _FakeHTTPResponse(200, self.files[rel_path])

        raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))


class CheckpointSyncTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ultron_ckpt_sync_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _tiny_loop_model(self, seed: int = 7) -> UltronLM:
        torch.manual_seed(seed)
        cfg = LMConfig(
            vocab_size=32,
            hidden_size=16,
            num_layers=4,
            num_heads=2,
            num_kv_heads=1,
            intermediate_size=32,
            context=24,
            qk_norm=True,
            tied_embeddings=True,
        )
        model = UltronLM(cfg)
        apply_layer_sharing(model, (0, 1, 0, 1))
        return model

    def test_save_load_roundtrip_sha256_retention_and_sharing_preserved(self) -> None:
        ckpt_dir = self.tmp / "ckpts"
        model = self._tiny_loop_model(seed=11)
        mat_p, other_p = split_parameters(model)
        muon = Muon(mat_p, lr=0.02)
        adam = torch.optim.AdamW(other_p, lr=0.004)
        sched = torch.optim.lr_scheduler.StepLR(adam, step_size=2, gamma=0.5)

        for step in (1, 2, 3):
            x = torch.randint(0, 32, (2, 6))
            logits, _ = model(x)
            loss = logits.pow(2).mean()
            muon.zero_grad()
            adam.zero_grad()
            loss.backward()
            muon.step()
            adam.step()
            sched.step()
            snap = save_resumable_state(
                ckpt_dir,
                step=step,
                total_steps=10,
                model=model,
                optimizers={"muon": muon, "adam": adam},
                lr_schedulers={"adam_sched": sched},
                extra_state={"cursor": step * 4, "config_fingerprint": "fp-abc"},
                run_id="unit-run",
                config_name="tiny",
                optimizer_name="muon",
                seed=11,
                loss=float(loss.item()),
                keep_last=2,
            )
            self.assertEqual(verify_snapshot_dir(snap), [])

        # Retention keeps only the newest 2 snapshots (step 2 and step 3)
        remaining = sorted(p.name for p in ckpt_dir.iterdir() if p.is_dir() and p.name.startswith("step-"))
        self.assertEqual(remaining, ["step-0000002", "step-0000003"])

        py_expected = random.random()
        torch_expected = torch.rand(4)
        # Re-save step 3 would advance RNG; reload step 3 into a brand-new model!
        saved_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        random.seed(999)
        torch.manual_seed(999)

        model2 = self._tiny_loop_model(seed=999)
        mat2, other2 = split_parameters(model2)
        muon2 = Muon(mat2, lr=0.02)
        adam2 = torch.optim.AdamW(other2, lr=0.004)
        sched2 = torch.optim.lr_scheduler.StepLR(adam2, step_size=2, gamma=0.5)

        loaded = load_resumable_state(
            ckpt_dir,
            model=model2,
            optimizers={"muon": muon2, "adam": adam2},
            lr_schedulers={"adam_sched": sched2},
            expected_fingerprint="fp-abc",
        )
        self.assertEqual(loaded["step"], 3)
        self.assertEqual(loaded["extra_state"]["cursor"], 12)
        self.assertEqual(sched2.last_epoch, sched.last_epoch)
        # Cross-layer parameter sharing identity is preserved in-place
        self.assertIs(
            model2.stack.blocks[0].attention.q_proj.weight,
            model2.stack.blocks[2].attention.q_proj.weight,
        )
        for k, ref in saved_weights.items():
            self.assertEqual(float((model2.state_dict()[k] - ref).abs().max().item()), 0.0)
        self.assertEqual(random.random(), py_expected)
        self.assertTrue(torch.equal(torch.rand(4), torch_expected))

    def test_corruption_path_traversal_and_fallback(self) -> None:
        ckpt_dir = self.tmp / "corrupt"
        m = self._tiny_loop_model(seed=3)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        save_resumable_state(ckpt_dir, step=2, total_steps=10, model=m, optimizers={"adam": opt}, keep_last=3)
        snap4 = save_resumable_state(ckpt_dir, step=4, total_steps=10, model=m, optimizers={"adam": opt}, keep_last=3)

        # Flip one byte in latest snapshot state.pt
        state_file = snap4 / "state.pt"
        raw = bytearray(state_file.read_bytes())
        raw[len(raw) // 2] ^= 0xFF
        state_file.write_bytes(bytes(raw))

        problems = verify_snapshot_dir(snap4)
        self.assertTrue(any("sha256" in p.lower() for p in problems), problems)

        with self.assertRaises(CheckpointIntegrityError):
            load_resumable_state(ckpt_dir, model=m, optimizers={"adam": opt}, fallback_to_previous=False)

        # Fallback cleanly recovers step 2
        recovered = load_resumable_state(ckpt_dir, model=m, optimizers={"adam": opt}, fallback_to_previous=True)
        self.assertEqual(recovered["step"], 2)

        # Manifest path traversal must be rejected
        manifest_path = snap4 / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"]["../escape.pt"] = {"sha256": "0" * 64, "bytes": 0}
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertTrue(any("unsafe" in p.lower() or "path" in p.lower() for p in verify_snapshot_dir(snap4)))

    def test_fingerprint_mismatch_raises(self) -> None:
        ckpt_dir = self.tmp / "fp"
        m = self._tiny_loop_model(seed=1)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        save_resumable_state(
            ckpt_dir,
            step=1,
            total_steps=5,
            model=m,
            optimizers={"adam": opt},
            extra_state={"config_fingerprint": "loop-muon-42"},
        )
        with self.assertRaises(CheckpointIntegrityError):
            load_resumable_state(ckpt_dir, model=m, expected_fingerprint="compact-adamw-42")

    def test_local_dir_sync_monotonic_guard_and_tamper_rejection(self) -> None:
        local_a = self.tmp / "local_a"
        local_b = self.tmp / "local_b"
        drive_dir = self.tmp / "drive_sync"
        backend = LocalDirSyncBackend(drive_dir)

        m = self._tiny_loop_model(seed=5)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        save_resumable_state(local_a, step=5, total_steps=10, model=m, optimizers={"adam": opt})

        mgr_a = CheckpointSyncManager(local_a, backends=[backend], save_every_steps=5, save_every_seconds=300.0)
        pushed = mgr_a.push_latest()
        self.assertEqual(pushed[0].action, "pushed")
        self.assertEqual(pushed[0].step, 5)
        self.assertTrue(pushed[0].verified)

        # Second fresh machine (e.g. next Colab/Kaggle session) pulls step 5
        mgr_b = CheckpointSyncManager(local_b, backends=[backend])
        pulled = mgr_b.pull_latest()
        self.assertEqual(pulled.action, "pulled")
        self.assertEqual(pulled.step, 5)
        self.assertTrue(pulled.verified)
        self.assertEqual(mgr_b.pull_latest().action, "up_to_date")

        # Stale worker at step 2 cannot overwrite remote step 5 unless force=True
        stale = self.tmp / "stale"
        save_resumable_state(stale, step=2, total_steps=10, model=m, optimizers={"adam": opt})
        res_stale = CheckpointSyncManager(stale, backends=[backend]).push_latest()
        self.assertEqual(res_stale[0].action, "skipped")
        self.assertIn("newer", (res_stale[0].reason or "").lower())

        # Corrupting remote step 8 must fail closed and leave local_b step 5 intact
        save_resumable_state(local_a, step=8, total_steps=10, model=m, optimizers={"adam": opt})
        mgr_a.push_latest()
        remote_state = drive_dir / "step-0000008" / "state.pt"
        bad = bytearray(remote_state.read_bytes())
        bad[0] ^= 0x55
        remote_state.write_bytes(bytes(bad))
        res_bad = mgr_b.pull_latest()
        self.assertEqual(res_bad.action, "skipped")
        self.assertEqual(load_resumable_state(local_b)["step"], 5)

    def test_huggingface_sync_backend_mocked_and_token_never_leaked(self) -> None:
        secret = "hf_SUPER_SECRET_TEST_TOKEN_987654321"
        opener = _FakeHubOpener(secret)
        logs: list[str] = []

        src = self.tmp / "hf_src"
        dst = self.tmp / "hf_dst"
        m = self._tiny_loop_model(seed=9)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        save_resumable_state(src, step=6, total_steps=12, model=m, optimizers={"adam": opt}, run_id="r1")

        backend = HuggingFaceSyncBackend(
            repo_id="owner/ultron-ckpts",
            prefix="runs/r1",
            private=True,
            token=secret,
            opener=opener,
            log=logs.append,
        )
        push_res = backend.push(src)
        self.assertEqual(push_res.action, "pushed")
        self.assertEqual(push_res.step, 6)
        self.assertTrue(opener.created_repos[0]["private"])
        self.assertIn("runs/r1/latest.json", opener.files)
        self.assertIn("runs/r1/step-0000006/state.pt", opener.files)

        pull_res = backend.pull(dst)
        self.assertEqual(pull_res.action, "pulled")
        self.assertEqual(pull_res.step, 6)
        self.assertTrue(pull_res.verified)
        self.assertEqual(load_resumable_state(dst)["step"], 6)

        # Secret token must never appear in logs or result representations
        combined_text = "\n".join(logs) + repr(push_res) + repr(pull_res)
        self.assertNotIn(secret, combined_text)

        # Missing token skips gracefully without crashing
        no_tok = HuggingFaceSyncBackend(
            repo_id="owner/ultron-ckpts",
            token="",
            env={},
            opener=opener,
            log=logs.append,
        )
        self.assertEqual(no_tok.push(src).action, "skipped")
        self.assertIsNone(resolve_hf_token(env={"HF_TOKEN": "   "}))
        self.assertEqual(resolve_hf_token(env={"HUGGINGFACE_TOKEN": "tok_x"}), "tok_x")
        self.assertIn(detect_runtime_environment(env={})["platform"], ("local", "colab", "kaggle", "lightning"))
        self.assertEqual(detect_runtime_environment(env={"KAGGLE_KERNEL_RUN_TYPE": "Interactive"})["platform"], "kaggle")

    def test_should_save_step_and_time_cadence(self) -> None:
        mgr = CheckpointSyncManager(self.tmp / "cad", save_every_steps=10, save_every_seconds=60.0)
        mgr.mark_saved(step=0, now_monotonic=100.0)
        self.assertFalse(mgr.should_save(step=5, now_monotonic=130.0))
        self.assertTrue(mgr.should_save(step=10, now_monotonic=130.0))
        self.assertTrue(mgr.should_save(step=3, now_monotonic=160.0))
        mgr.mark_saved(step=10, now_monotonic=160.0)
        self.assertFalse(mgr.should_save(step=10, now_monotonic=160.0))

    def test_math16_exact_resume_equivalence_muon_loop_and_sync(self) -> None:
        report = check_resume_equivalence(
            work_dir=self.tmp / "eq",
            config_name="loop",
            optimizer_name="muon",
            prompt_style_version=2,
            total_steps=6,
            split_step=3,
            batch_size=4,
            train_per_family=2,
            seed=42,
            dtype="int8",
            aux_family_weight=0.22,
            aux_arity_weight=0.08,
            consistency_weight=0.12,
            z_loss_coef=1e-4,
            sign_slot_weight=2.0,
            ema_decay=0.95,
            delete_prob=0.12,
            bpe_split_prob=0.16,
            swap_prob=0.04,
            insert_max=1,
        )
        self.assertEqual(report["resumed_from_step"], 3)
        self.assertEqual(report["pulled_step"], 3)
        self.assertEqual(report["max_weight_diff"], 0.0)
        self.assertEqual(report["max_loss_diff"], 0.0)
        self.assertEqual(report["checksum_problems"], 0)
        self.assertTrue(report["exact_match"])

    def test_math16_stop_check_pause_and_resume_completes(self) -> None:
        ckpt_a = self.tmp / "pause_a"
        ckpt_b = self.tmp / "pause_b"
        remote = self.tmp / "pause_remote"
        out_dir = self.tmp / "pause_out"
        backend = LocalDirSyncBackend(remote)

        calls = {"n": 0}

        def _stop_after_two() -> bool:
            calls["n"] += 1
            return calls["n"] >= 2

        mgr1 = CheckpointSyncManager(ckpt_a, backends=[backend], save_every_steps=100)
        r1 = train_math16_weights(
            config_name="smoke",
            out_dir=out_dir,
            steps=4,
            batch_size=4,
            train_per_family=2,
            eval_numbers_per_family=1,
            eval_phrasings_per_family=1,
            eval_limit=2,
            max_new_tokens=8,
            seed=42,
            dtype="fp32",
            checkpoint_dir=ckpt_a,
            resume=True,
            sync_manager=mgr1,
            stop_check=_stop_after_two,
            skip_eval=True,
        )
        self.assertTrue(r1["paused"])
        self.assertEqual(r1["completed_step"], 2)
        self.assertFalse((out_dir / "model.safetensors").exists())

        # New session on a fresh directory pulls step 2 and finishes steps 3..4
        mgr2 = CheckpointSyncManager(ckpt_b, backends=[backend], save_every_steps=2)
        r2 = train_math16_weights(
            config_name="smoke",
            out_dir=out_dir,
            steps=4,
            batch_size=4,
            train_per_family=2,
            eval_numbers_per_family=1,
            eval_phrasings_per_family=1,
            eval_limit=2,
            max_new_tokens=8,
            seed=42,
            dtype="fp32",
            checkpoint_dir=ckpt_b,
            resume=True,
            sync_manager=mgr2,
            skip_eval=True,
        )
        self.assertFalse(r2["paused"])
        self.assertEqual(r2["resumed_from_step"], 2)
        self.assertEqual(r2["completed_step"], 4)
        self.assertEqual(r2["checksum_problems"], 0)
        self.assertTrue((out_dir / "model.safetensors").is_file())

    def test_resumable_train_cli_equivalence_and_sync_only(self) -> None:
        from tools.resumable_train import main as cli_main

        out_eq = self.tmp / "cli_eq"
        rc = cli_main([
            "--verify-equivalence",
            "--config", "smoke",
            "--optimizer", "adamw",
            "--steps", "4",
            "--split-step", "2",
            "--batch-size", "4",
            "--train-per-family", "2",
            "--out", str(out_eq),
        ])
        self.assertEqual(rc, 0)
        metrics = json.loads((out_eq / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["max_weight_diff"], 0.0)
        self.assertEqual(metrics["max_loss_diff"], 0.0)
        self.assertEqual(metrics["checksum_problems"], 0)

        # Standalone --sync-only push / pull / verify
        src = self.tmp / "cli_src"
        rem = self.tmp / "cli_rem"
        dst = self.tmp / "cli_dst"
        m = self._tiny_loop_model(seed=2)
        save_resumable_state(src, step=3, total_steps=5, model=m, optimizers={})
        self.assertEqual(cli_main(["--sync-only", "push", "--checkpoint-dir", str(src), "--sync-dir", str(rem)]), 0)
        self.assertEqual(cli_main(["--sync-only", "pull", "--checkpoint-dir", str(dst), "--sync-dir", str(rem)]), 0)
        self.assertEqual(cli_main(["--sync-only", "verify", "--checkpoint-dir", str(dst)]), 0)
        self.assertEqual(cli_main(["--sync-only", "status", "--checkpoint-dir", str(dst), "--sync-dir", str(rem)]), 0)

    def test_resumable_notebook_contract(self) -> None:
        nb_path = ROOT / "notebooks" / "ULTRON_RESUMABLE_GPU_TRAIN.ipynb"
        self.assertTrue(nb_path.is_file(), f"missing notebook: {nb_path}")
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(data.get("nbformat"), 4)
        cells = data.get("cells", [])
        self.assertGreaterEqual(len(cells), 4)
        joined = "\n".join("".join(c.get("source", [])) for c in cells)
        self.assertIn("tools/resumable_train.py", joined)
        self.assertIn("HF_TOKEN", joined)
        self.assertIn("single", joined.lower())
        # Must never embed real secrets or multi-account credential arrays
        self.assertNotIn("hf_live_", joined)
        self.assertNotIn("ACCOUNTS =", joined)
        for token_name in ("ghp_", "github_pat_", "sk-proj-"):
            self.assertNotIn(token_name, joined)
        self.assertFalse(os.path.isabs(str(nb_path.relative_to(ROOT))))


if __name__ == "__main__":
    unittest.main()
