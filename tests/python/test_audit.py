"""Tests for Generation 27: deduplicated reproducibility audit and tamper-evident frozen ledger."""

from __future__ import annotations

import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.audit import (  # noqa: E402
    AUDIT_STATUSES,
    CAUSE_CATEGORIES,
    AuditError,
    attach_causes,
    canonical_registry_sha256,
    classify_audit_entry,
    detect_missing_paths,
    freeze_ledger,
    group_by_command,
    run_audit,
    summarise_audit,
    verify_frozen_ledger,
)
from ultron_core.registry import Benchmark, Registry  # noqa: E402


def _bench(**overrides) -> Benchmark:
    base = dict(
        name="m1",
        value=1.0,
        unit="",
        command="producer.py --out {out}",
        key="a",
        out="/tmp/unit-audit",
        revision="abc1234",
        checkpoint=None,
        notes="",
        tolerance=0.0,
    )
    base.update(overrides)
    return Benchmark(**base)


class CommandGroupingTests(unittest.TestCase):
    def test_groups_share_expanded_command_and_preserve_order(self) -> None:
        reg = Registry(benchmarks=[
            _bench(name="a", command="run.py --out {out}", out="/tmp/o1", key="x"),
            _bench(name="b", command="other.py --out {out}", out="/tmp/o2", key="x"),
            _bench(name="c", command="run.py --out {out}", out="/tmp/o1", key="y"),
            _bench(name="d", command="run.py --out {out}", out="/tmp/o3", key="x"),
        ])
        groups = group_by_command(reg.benchmarks)
        self.assertEqual(len(groups), 3)
        self.assertEqual([b.name for b in groups[0].benchmarks], ["a", "c"])
        self.assertEqual([b.name for b in groups[1].benchmarks], ["b"])
        self.assertEqual([b.name for b in groups[2].benchmarks], ["d"])

    def test_detect_missing_paths_catches_checkpoint_and_cli_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            present = Path(tmp) / "present"
            present.mkdir()
            absent_draft = Path(tmp) / "no-draft"
            b = _bench(
                name="spec",
                checkpoint=str(present),
                command=f"spec.py --target {present} --draft {absent_draft} --out {{out}}",
            )
            missing = detect_missing_paths(b)
            self.assertEqual(missing, [str(absent_draft)])

    def test_detect_missing_paths_ignores_self_trained_checkpoint_output(self) -> None:
        b = _bench(
            name="ladder",
            checkpoint="/tmp/ultron-ladder/does-not-exist-yet",
            command="tools/size_ladder.py --train 796k --steps 10 --json {out}/metrics.json",
        )
        # size_ladder --train produces its own checkpoint rather than reading it.
        self.assertEqual(detect_missing_paths(b), [])


class ClassifyAndRunAuditTests(unittest.TestCase):
    def test_classify_exact_within_tolerance_and_drifted(self) -> None:
        exact_b = _bench(name="e", value=0.5, tolerance=0.0)
        tol_b = _bench(name="t", value=100.0, tolerance=20.0)

        e = classify_audit_entry(exact_b, 0.5, seconds=0.1)
        self.assertEqual(e.status, "exact")
        self.assertEqual(e.delta, 0.0)

        w = classify_audit_entry(tol_b, 112.5, seconds=0.2)
        self.assertEqual(w.status, "within_tolerance")
        self.assertAlmostEqual(w.delta or 0.0, 12.5)

        d = classify_audit_entry(exact_b, 0.4, seconds=0.3)
        self.assertEqual(d.status, "drifted")
        self.assertAlmostEqual(d.delta or 0.0, -0.1)
        self.assertIn(d.status, AUDIT_STATUSES)

    def test_run_audit_deduplicates_shared_command_to_one_execution(self) -> None:
        script = textwrap.dedent("""\
            import json, pathlib, sys
            out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            counter = out / "calls.txt"
            n = int(counter.read_text()) + 1 if counter.exists() else 1
            counter.write_text(str(n))
            (out / "metrics.json").write_text(json.dumps({"a": 1.0, "b": 2.5, "c": 9.0}))
            """)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "shared.py").write_text(script, encoding="utf-8")
            out_dir = root / "out"
            absent = root / "missing-draft"
            reg = Registry(benchmarks=[
                _bench(name="m_exact", value=1.0, command="shared.py --out {out}", key="a", out=str(out_dir)),
                _bench(name="m_tol", value=2.0, tolerance=1.0, command="shared.py --out {out}", key="b", out=str(out_dir)),
                _bench(name="m_drift", value=3.0, command="shared.py --out {out}", key="c", out=str(out_dir)),
                _bench(name="m_nokey", value=0.0, command="shared.py --out {out}", key="nope", out=str(out_dir)),
                _bench(
                    name="m_prereq",
                    value=0.0,
                    command=f"shared.py --draft {absent} --out {{out}}",
                    key="a",
                    out=str(root / "out2"),
                ),
            ])
            entries = run_audit(reg.benchmarks, repository=root, timeout=30.0)
            # Four entries share shared.py --out out_dir -> executed EXACTLY once!
            self.assertEqual(int((out_dir / "calls.txt").read_text()), 1)
            by_name = {e.name: e for e in entries}
            self.assertEqual(by_name["m_exact"].status, "exact")
            self.assertEqual(by_name["m_tol"].status, "within_tolerance")
            self.assertEqual(by_name["m_drift"].status, "drifted")
            self.assertEqual(by_name["m_nokey"].status, "missing_key")
            self.assertEqual(by_name["m_prereq"].status, "missing_prerequisite")

            summary = summarise_audit(entries, unique_commands=2)
            self.assertEqual(summary["total"], 5)
            self.assertEqual(summary["reproduced"], 2)
            self.assertEqual(summary["counts"]["drifted"], 1)
            self.assertEqual(summary["counts"]["missing_key"], 1)
            self.assertEqual(summary["counts"]["missing_prerequisite"], 1)
            self.assertAlmostEqual(summary["command_dedup_ratio"], 2.5)


class FrozenLedgerTests(unittest.TestCase):
    def test_freeze_requires_causes_for_every_non_exact_entry(self) -> None:
        b_ok = _bench(name="ok", value=1.0)
        b_bad = _bench(name="bad", value=1.0)
        entries = [
            classify_audit_entry(b_ok, 1.0, seconds=0.1),
            classify_audit_entry(b_bad, 0.5, seconds=0.1),
        ]
        with self.assertRaises(AuditError):
            freeze_ledger([b_ok, b_bad], entries, revision="abc1234", require_causes=True)

        annotated = attach_causes(entries, {
            "bad": ("upstream_corpus_change", "Gen 21 doubled wordings from 3 to 6"),
        })
        self.assertIn("upstream_corpus_change", CAUSE_CATEGORIES)
        payload = freeze_ledger([b_ok, b_bad], annotated, revision="abc1234", require_causes=True)
        self.assertEqual(payload["registry_sha256"], canonical_registry_sha256([b_ok, b_bad]))

        with tempfile.TemporaryDirectory() as tmp:
            reg_path = Path(tmp) / "registry.json"
            led_path = Path(tmp) / "ledger.frozen.json"
            Registry(benchmarks=[b_ok, b_bad]).save(reg_path)
            led_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            problems = verify_frozen_ledger(led_path, reg_path)
            self.assertEqual(problems, [])

            # Adding a post-freeze audit entry is allowed when allow_extra=True (default)
            reg_plus = Registry(benchmarks=[b_ok, b_bad, _bench(name="audit-meta", value=2.0)])
            reg_plus.save(reg_path)
            self.assertEqual(verify_frozen_ledger(led_path, reg_path, allow_extra=True), [])
            self.assertTrue(verify_frozen_ledger(led_path, reg_path, allow_extra=False))

            # Tampering with a frozen benchmark value in registry.json breaks the seal
            reg_tampered = Registry(benchmarks=[_bench(name="ok", value=999.0), b_bad])
            reg_tampered.save(reg_path)
            reg_probs = verify_frozen_ledger(led_path, reg_path)
            self.assertTrue(any("sha256" in p or "value" in p for p in reg_probs))

            # Tampering with ledger.frozen.json itself breaks ledger_sha256
            Registry(benchmarks=[b_ok, b_bad]).save(reg_path)
            tampered_payload = json.loads(led_path.read_text(encoding="utf-8"))
            tampered_payload["entries"][0]["fresh"] = 999.0
            led_path.write_text(json.dumps(tampered_payload), encoding="utf-8")
            led_probs = verify_frozen_ledger(led_path, reg_path)
            self.assertTrue(any("ledger_sha256" in p for p in led_probs))

    def test_attach_causes_rejects_unknown_category(self) -> None:
        e = classify_audit_entry(_bench(name="x", value=1.0), 2.0, seconds=0.1)
        with self.assertRaises(AuditError):
            attach_causes([e], {"x": ("made_up_reason", "nope")})


class AuditCliTests(unittest.TestCase):
    def test_cli_verify_freeze_writes_metrics_and_exits_zero(self) -> None:
        tools_dir = str(ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import audit_ledger  # noqa: E402

        b1 = _bench(name="one", value=2.0)
        b2 = _bench(name="two", value=5.0, key="b")
        entries = [
            classify_audit_entry(b1, 2.0, seconds=0.05),
            classify_audit_entry(b2, 5.0, seconds=0.05),
        ]
        payload = freeze_ledger([b1, b2], entries, revision="deadbee", require_causes=True)
        with tempfile.TemporaryDirectory() as tmp:
            reg_path = Path(tmp) / "registry.json"
            led_path = Path(tmp) / "ledger.frozen.json"
            out_dir = Path(tmp) / "out"
            Registry(benchmarks=[b1, b2]).save(reg_path)
            led_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            rc = audit_ledger.main([
                "--registry", str(reg_path),
                "--verify-freeze", str(led_path),
                "--out", str(out_dir),
            ])
            self.assertEqual(rc, 0)
            metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["seal_valid"], 1)
            self.assertEqual(metrics["summary"]["total"], 2)
            self.assertEqual(metrics["summary"]["exact_rate"], 1.0)


class CommittedLedgerIntegrationTests(unittest.TestCase):
    def test_committed_frozen_ledger_verifies_cleanly(self) -> None:
        ledger_path = ROOT / "benchmarks" / "ledger.frozen.json"
        registry_path = ROOT / "benchmarks" / "registry.json"
        self.assertTrue(ledger_path.is_file(), "benchmarks/ledger.frozen.json missing")
        problems = verify_frozen_ledger(ledger_path, registry_path, allow_extra=True)
        self.assertEqual(problems, [])
        raw = json.loads(ledger_path.read_text(encoding="utf-8"))
        self.assertEqual(raw["summary"]["total"], 57)
        self.assertEqual(raw["summary"]["unique_commands"], 26)
        for entry in raw["entries"]:
            if entry["status"] != "exact":
                self.assertIn(entry["cause_category"], CAUSE_CATEGORIES)
                self.assertTrue(entry["cause_note"].strip())

    def test_repair_gate_and_summary_scripts_run_without_pythonpath(self) -> None:
        import os
        import subprocess
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        for script in ("tools/repair_gate_eval.py", "tools/summary_eval.py"):
            with tempfile.TemporaryDirectory() as tmp:
                res = subprocess.run(
                    [sys.executable, script, "--out", tmp],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(res.returncode, 0, f"{script} failed without PYTHONPATH: {res.stderr}")
                self.assertTrue((Path(tmp) / "metrics.json").is_file())


if __name__ == "__main__":
    unittest.main()
