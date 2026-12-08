"""Generation 27 CLI: deduplicated reproducibility audit and frozen ledger tool.

    python3 tools/audit_ledger.py --plan
    python3 tools/audit_ledger.py --run --out /tmp/ultron-audit
    python3 tools/audit_ledger.py --run --groups 0,1,2 --resume /tmp/ultron-audit/audit.json --out /tmp/ultron-audit
    python3 tools/audit_ledger.py --freeze benchmarks/ledger.frozen.json --from-audit /tmp/ultron-audit/audit.json --causes causes.json
    python3 tools/audit_ledger.py --verify-freeze benchmarks/ledger.frozen.json --out /tmp/ultron-reg-audit
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.audit import (  # noqa: E402
    AuditEntry,
    AuditError,
    attach_causes,
    capture_environment,
    freeze_ledger,
    group_by_command,
    load_frozen_ledger,
    run_audit,
    summarise_audit,
    verify_frozen_ledger,
)
from ultron_core.registry import Registry, RegistryError  # noqa: E402

DEFAULT_REGISTRY = ROOT / "benchmarks" / "registry.json"


def _head_revision(repository: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repository,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _parse_group_indices(spec: str, total: int) -> set[int]:
    indices: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            for idx in range(lo, hi + 1):
                if 0 <= idx < total:
                    indices.add(idx)
        else:
            idx = int(token)
            if 0 <= idx < total:
                indices.add(idx)
    return indices


def _load_existing(path: Path) -> dict[str, AuditEntry]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {row["name"]: AuditEntry.from_dict(row) for row in raw.get("entries", [])}


def _save_audit_checkpoint(
    out_dir: Path,
    entries_by_name: dict[str, AuditEntry],
    order: list[str],
    *,
    revision: str,
    env: dict[str, Any],
    total_groups: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered = [entries_by_name[name] for name in order if name in entries_by_name]
    payload = {
        "revision": revision,
        "environment": env,
        "summary": summarise_audit(ordered, unique_commands=total_groups),
        "entries": [e.to_dict() for e in ordered],
    }
    (out_dir / "audit.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--plan", action="store_true", help="print deduplicated command plan")
    parser.add_argument("--run", action="store_true", help="execute benchmarks and record audit.json")
    parser.add_argument("--groups", default=None, help="subset of group indices (e.g. 0-5,10)")
    parser.add_argument("--names", default=None, help="comma-separated benchmark names to include")
    parser.add_argument("--exclude-prefix", default=None, help="exclude benchmark names starting with prefix")
    parser.add_argument("--resume", type=Path, default=None, help="existing audit.json to resume from")
    parser.add_argument("--reuse-outputs", action="store_true", help="read existing metrics.json when present")
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--out", type=Path, default=Path("/tmp/ultron-audit"))
    parser.add_argument("--freeze", type=Path, default=None, help="write SHA-256 frozen ledger to PATH")
    parser.add_argument("--from-audit", type=Path, default=None, help="audit.json input for --freeze")
    parser.add_argument("--causes", type=Path, default=None, help="JSON map {name: [category, note]}")
    parser.add_argument("--revision", default=None, help="override revision tag stored in frozen ledger")
    parser.add_argument("--scope", default="generations_1_through_26")
    parser.add_argument("--verify-freeze", type=Path, default=None, help="verify frozen ledger integrity")
    parser.add_argument("--strict", action="store_true", help="disallow unfrozen extra entries on verify")
    args = parser.parse_args(argv)

    try:
        registry = Registry.load(args.registry)
    except (OSError, RegistryError) as error:
        print(f"cannot read registry {args.registry}: {error}", file=sys.stderr)
        return 1

    benchmarks = list(registry.benchmarks)
    if args.exclude_prefix:
        benchmarks = [b for b in benchmarks if not b.name.startswith(args.exclude_prefix)]
    if args.names:
        wanted = {n.strip() for n in args.names.split(",") if n.strip()}
        benchmarks = [b for b in benchmarks if b.name in wanted]

    if args.verify_freeze is not None:
        problems = verify_frozen_ledger(
            args.verify_freeze,
            args.registry,
            allow_extra=not args.strict,
        )
        valid = len(problems) == 0
        summary: dict[str, Any] = {}
        try:
            frozen = load_frozen_ledger(args.verify_freeze)
            summary = dict(frozen.get("summary", {}))
            frozen_rev = frozen.get("frozen_at_revision", "")
            ledger_sha = frozen.get("ledger_sha256", "")
            reg_sha = frozen.get("registry_sha256", "")
        except AuditError:
            frozen_rev = ""
            ledger_sha = ""
            reg_sha = ""

        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            metrics = {
                "seal_valid": 1 if valid else 0,
                "problem_count": len(problems),
                "problems": problems,
                "frozen_at_revision": frozen_rev,
                "ledger_sha256": ledger_sha,
                "registry_sha256": reg_sha,
                "summary": summary,
            }
            (args.out / "metrics.json").write_text(
                json.dumps(metrics, indent=2) + "\n", encoding="utf-8",
            )

        if valid:
            total = summary.get("total", 0)
            repro = summary.get("reproduced", 0)
            exact = summary.get("counts", {}).get("exact", 0)
            print(
                f"FROZEN LEDGER OK ({args.verify_freeze}): "
                f"{total} entries, {repro}/{total} reproduced, {exact}/{total} exact, "
                f"sha256={ledger_sha[:12]}..."
            )
            return 0
        print(f"FROZEN LEDGER INVALID ({len(problems)} problem(s)):")
        for problem in problems:
            print(f"  {problem}")
        return 1

    if args.freeze is not None:
        if args.from_audit is None:
            print("--freeze requires --from-audit PATH", file=sys.stderr)
            return 2
        audit_raw = json.loads(args.from_audit.read_text(encoding="utf-8"))
        entries = [AuditEntry.from_dict(row) for row in audit_raw["entries"]]
        if args.causes is not None:
            causes_raw = json.loads(args.causes.read_text(encoding="utf-8"))
            causes_map = {k: (str(v[0]), str(v[1])) for k, v in causes_raw.items()}
            entries = attach_causes(entries, causes_map)
        rev = args.revision or audit_raw.get("revision") or _head_revision(ROOT)
        env = audit_raw.get("environment") or capture_environment()
        try:
            payload = freeze_ledger(
                benchmarks,
                entries,
                revision=rev,
                environment=env,
                scope=args.scope,
                require_causes=True,
            )
        except AuditError as error:
            print(f"cannot freeze ledger: {error}", file=sys.stderr)
            return 1
        args.freeze.parent.mkdir(parents=True, exist_ok=True)
        args.freeze.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            f"wrote {args.freeze}: {payload['summary']['total']} entries, "
            f"ledger_sha256={payload['ledger_sha256'][:16]}..."
        )
        return 0

    groups = group_by_command(benchmarks, repository=ROOT)
    if args.plan:
        print(f"Audit plan: {len(benchmarks)} benchmarks across {len(groups)} unique commands "
              f"({len(benchmarks) / len(groups):.2f}x dedup)")
        for group in groups:
            flag = f"  [MISSING: {', '.join(group.missing_paths)}]" if group.missing_paths else ""
            names = ", ".join(b.name for b in group.benchmarks)
            print(f"  [{group.index:02d}] ({len(group.benchmarks):2d}) {group.command}{flag}")
            print(f"       -> {names}")
        return 0

    if not args.run:
        parser.print_help()
        return 2

    resume_path = args.resume or (args.out / "audit.json")
    prior = _load_existing(resume_path) if args.resume is not None else {}
    selected_benchmarks = list(benchmarks)
    if args.groups is not None:
        selected_indices = _parse_group_indices(args.groups, len(groups))
        selected_benchmarks = [
            b for g in groups if g.index in selected_indices for b in g.benchmarks
        ]

    revision = args.revision or _head_revision(ROOT)
    env = capture_environment()
    all_order = [b.name for b in benchmarks]
    saved_entries = dict(prior)

    def _on_group_done(group: Any, group_entries: list[AuditEntry]) -> None:
        for entry in group_entries:
            saved_entries[entry.name] = entry
            delta_s = "" if entry.delta is None else f" delta={entry.delta:+.6g}"
            fresh_s = "NONE" if entry.fresh is None else f"{entry.fresh:g}"
            print(
                f"  [{entry.status:<20}] {entry.name:<38} "
                f"rec={entry.recorded:g} fresh={fresh_s}{delta_s} ({entry.seconds:.1f}s)",
                flush=True,
            )
        _save_audit_checkpoint(
            args.out,
            saved_entries,
            all_order,
            revision=revision,
            env=env,
            total_groups=len(groups),
        )

    print(f"Running audit @ {revision}: {len(selected_benchmarks)} benchmarks selected "
          f"({len(prior)} loaded from resume)", flush=True)
    run_audit(
        selected_benchmarks,
        repository=ROOT,
        timeout=args.timeout,
        existing=prior,
        reuse_outputs=args.reuse_outputs,
        on_group_done=_on_group_done,
    )
    _save_audit_checkpoint(
        args.out,
        saved_entries,
        all_order,
        revision=revision,
        env=env,
        total_groups=len(groups),
    )
    final_entries = [saved_entries[n] for n in all_order if n in saved_entries]
    summary = summarise_audit(final_entries, unique_commands=len(groups))
    print(f"Saved {len(final_entries)}/{len(benchmarks)} entries to {args.out / 'audit.json'}: "
          f"{summary['counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
