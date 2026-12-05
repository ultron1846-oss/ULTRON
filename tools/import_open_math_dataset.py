#!/usr/bin/env python3
"""Import open-source maths data — and keep only rows that can be checked.

The owner authorised using other open-source training data, cherry-picking the
maths. This tool does that without weakening the project's rule that training
rows are verified:

  * it fetches a **pinned commit** of a public repository (reproducible),
  * it verifies every row's arithmetic **independently** wherever the source
    exposes a checkable claim (GSM8K's ``<<48+24=72>>`` calculator annotations),
  * it drops rows it cannot verify, and reports why,
  * it records licence, attribution, source digest and counts in a manifest.

What it does NOT do: it does not treat an external row as equivalent to a
locally generated, generator-verified row. Rows carry
``validation: "arithmetic_annotations_verified"`` and live in their own file, so
a later decision about mixing them is explicit rather than accidental.

Network access is limited to github.com / codeload.github.com / api.github.com.
No weights are downloaded. No model is called.

Usage
-----
    python3 tools/import_open_math_dataset.py --source gsm8k --limit 2000
    python3 tools/import_open_math_dataset.py --source gsm8k --dry-run --limit 200
    python3 tools/import_open_math_dataset.py --source gsm8k --from-file train.jsonl
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import re
import sys
import tarfile
import urllib.request
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:  # pragma: no cover - script import shim
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tools.retry_fetch import open_with_retry  # noqa: E402

IMPORTER_VERSION = "1.0.0"
API = "https://api.github.com"
CODELOAD = "https://codeload.github.com"

MAX_QUESTION_CHARS = 800
MAX_ANSWER_CHARS = 40
MAX_STEPS_CHARS = 1600
MAX_ANNOTATIONS = 40
EXPRESSION_DEPTH = 12

SOURCES = {
    "gsm8k": {
        "repo": "openai/grade-school-math",
        "member": "grade_school_math/data/train.jsonl",
        "format": "gsm8k",
        "license": "MIT",
        "attribution": "GSM8K (Cobbe et al., 2021, OpenAI)",
        "homepage": "https://github.com/openai/grade-school-math",
        "ref": "master",
        "has_steps": True,
    },
    "svamp": {
        "repo": "arkilpatel/SVAMP",
        "member": "SVAMP.json",
        "format": "equation_answer",
        "license": "MIT",
        "attribution": "SVAMP (Patel et al., 2021)",
        "homepage": "https://github.com/arkilpatel/SVAMP",
        "ref": "main",
        "has_steps": False,
    },
}

ANNOTATION = re.compile(r"<<([^<>]{1,80})=([^<>]{1,40})>>")
FINAL_ANSWER = re.compile(r"####\s*(-?\d+(?:\.\d+)?)")


class ImportError_(RuntimeError):
    """Raised when a source cannot be fetched or parsed at all."""


# --------------------------------------------------------------------------- #
# exact arithmetic (bounded, no eval)
# --------------------------------------------------------------------------- #

_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd, ast.Load,
)


def exact_value(text: str) -> Fraction | None:
    """Evaluate a simple arithmetic expression exactly, or return None.

    Only + - * / parentheses and numeric literals are accepted. This is a
    whitelist over the AST, never ``eval``, and it is depth-bounded.
    """
    if not isinstance(text, str) or not text.strip() or len(text) > 120:
        return None
    cleaned = text.replace("×", "*").replace("÷", "/").replace("−", "-").replace(",", "")
    cleaned = re.sub(r"\s+", "", cleaned).replace("$", "")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None
    if any(not isinstance(node, _ALLOWED_NODES) for node in ast.walk(tree)):
        return None
    try:
        return _eval_node(tree.body, depth=0)
    except (ZeroDivisionError, ValueError, TypeError, RecursionError):
        return None


def _eval_node(node, depth: int) -> Fraction:
    if depth > EXPRESSION_DEPTH:
        raise ValueError("expression too deep")
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("only numeric literals")
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp):
        value = _eval_node(node.operand, depth + 1)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, depth + 1)
        right = _eval_node(node.right, depth + 1)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
    raise ValueError("unsupported operator")


# --------------------------------------------------------------------------- #
# fetching (pinned)
# --------------------------------------------------------------------------- #

def _opener(url: str, timeout: int = 60):
    """Open a pinned URL, retrying transient failures.

    The retry lives here rather than at every call site so that a caller passing its
    own ``opener`` (the tests do) keeps full control of the attempt count.
    """
    request = urllib.request.Request(url, headers={"User-Agent": f"ultron-importer/{IMPORTER_VERSION}"})

    def attempt(_url: str, timeout: float = 60) -> object:
        return urllib.request.urlopen(request, timeout=timeout)

    return open_with_retry(url, opener=attempt, timeout=timeout)


def resolve_commit(repo: str, ref: str = "master", opener=None) -> str:
    """Pin a ref to a full commit SHA so an import can be reproduced exactly."""
    if re.fullmatch(r"[0-9a-f]{40}", ref):
        return ref
    open_fn = opener or _opener
    with open_fn(f"{API}/repos/{repo}/commits/{ref}") as response:
        payload = json.loads(response.read().decode("utf-8"))
    sha = payload.get("sha")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ImportError_(f"could not resolve {repo}@{ref} to a commit SHA")
    return sha


def fetch_member(repo: str, commit: str, member: str, opener=None) -> bytes:
    """Download one file out of a repository tarball at a pinned commit."""
    open_fn = opener or _opener
    with open_fn(f"{CODELOAD}/{repo}/tar.gz/{commit}") as response:
        blob = response.read()
    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
            for entry in archive.getmembers():
                if entry.name.endswith("/" + member) and entry.isfile():
                    handle = archive.extractfile(entry)
                    if handle is None:
                        break
                    return handle.read()
    except tarfile.TarError as exc:
        raise ImportError_(f"source archive is not a readable tar.gz: {exc}") from exc
    raise ImportError_(f"{member} not found in {repo}@{commit}")


def sha256_of(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


# --------------------------------------------------------------------------- #
# parsing and verifying
# --------------------------------------------------------------------------- #

def verify_gsm8k_row(row: object) -> tuple[dict | None, str]:
    """Return (record, "") for a verifiable row, else (None, reason).

    A row is kept only when every ``<<expr=result>>`` annotation recomputes
    exactly AND the stated final answer equals the last annotation's result.
    Rows that only assert an answer are dropped: they cannot be checked.
    """
    if not isinstance(row, dict):
        return None, "not an object"
    question, answer = row.get("question"), row.get("answer")
    if not isinstance(question, str) or not isinstance(answer, str):
        return None, "missing question/answer"
    question, answer = " ".join(question.split()), answer.strip()
    if not 3 <= len(question) <= MAX_QUESTION_CHARS:
        return None, "question length"
    if len(answer) > MAX_STEPS_CHARS:
        return None, "solution too long"

    final = FINAL_ANSWER.search("####" + answer.rsplit("####", 1)[-1]) if "####" in answer else None
    if final is None:
        return None, "no final answer marker"
    stated = final.group(1)
    if len(stated) > MAX_ANSWER_CHARS:
        return None, "answer too long"

    annotations = ANNOTATION.findall(answer)
    if not annotations:
        return None, "no checkable annotations"
    if len(annotations) > MAX_ANNOTATIONS:
        return None, "too many annotations"

    last_result = None
    for expression, claimed in annotations:
        computed = exact_value(expression)
        if computed is None:
            return None, "unparseable annotation expression"
        if exact_value(claimed) is None:
            return None, "unparseable annotation result"
        if computed != exact_value(claimed):
            return None, "annotation arithmetic is wrong"
        last_result = computed
    if last_result is None or exact_value(stated) is None:
        return None, "final answer is not a number"
    if last_result != exact_value(stated):
        return None, "final answer disagrees with the last annotation"

    steps = [line.strip() for line in answer.splitlines() if line.strip()]
    steps = [line for line in steps if not line.startswith("####")]
    if not steps:
        return None, "no worked steps"
    return {
        "question": question,
        "steps": steps,
        "answer": stated,
        "annotations": len(annotations),
    }, ""


def verify_equation_row(row: object) -> tuple[dict | None, str]:
    """Verify a row that states its own equation (SVAMP-style).

    The equation is recomputed exactly; the row is kept only when that equals
    the stated answer. These rows carry no worked steps, so they can teach
    answer prediction but not reasoning traces - recorded rather than hidden.
    """
    if not isinstance(row, dict):
        return None, "not an object"
    body, question = row.get("Body"), row.get("Question")
    equation, answer = row.get("Equation"), row.get("Answer")
    if not all(isinstance(item, str) for item in (body, question, equation)):
        return None, "missing body/question/equation"
    if answer is None:
        return None, "missing answer"
    prompt = " ".join(f"{body} {question}".split())
    if not 3 <= len(prompt) <= MAX_QUESTION_CHARS:
        return None, "question length"
    computed = exact_value(equation)
    if computed is None:
        return None, "unparseable equation"
    stated = exact_value(str(answer))
    if stated is None:
        return None, "unparseable answer"
    if computed != stated:
        return None, "equation does not equal the stated answer"
    return {
        "question": prompt,
        "steps": [],
        "answer": str(answer).strip(),
        "annotations": 1,
        "equation": " ".join(equation.split()),
    }, ""


VERIFIERS = {"gsm8k": verify_gsm8k_row, "equation_answer": verify_equation_row}


def load_rows(raw: bytes, source: str) -> list:
    """Accept both a JSON array (SVAMP) and JSONL (GSM8K)."""
    text = raw.decode("utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        payload = json.loads(text)
        return payload if isinstance(payload, list) else []
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def build_records(rows, *, source: str, commit: str, limit: int | None = None,
                  seen: set[str] | None = None) -> dict:
    """Verify rows, dedupe by normalised question, and summarise refusals."""
    config = SOURCES[source]
    verify = VERIFIERS[config["format"]]
    seen = seen if seen is not None else set()
    records, rejected, counts = [], {}, 0
    for row in rows:
        verified, reason = verify(row)
        if verified is None:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        key = verified["question"].casefold()
        if key in seen:
            rejected["duplicate question"] = rejected.get("duplicate question", 0) + 1
            continue
        seen.add(key)
        identity = hashlib.sha256(
            json.dumps({"source": source, "question": verified["question"]},
                       sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        record = {
            "id": identity,
            "source": source,
            "question": verified["question"],
            "steps": verified["steps"],
            "answer": verified["answer"],
            "annotations_verified": verified["annotations"],
            "has_steps": bool(verified["steps"]),
            "validation": "arithmetic_annotations_verified",
            "license": config["license"],
            "attribution": config["attribution"],
            "provenance": f"{config['repo']}@{commit}:{config['member']}",
        }
        if verified.get("equation"):
            record["equation"] = verified["equation"]
        records.append(record)
        counts += 1
        if limit is not None and counts >= limit:
            break
    return {"records": records, "rejected": rejected, "kept": len(records)}


def write_dataset(path: Path, result: dict, manifest_extra: dict) -> dict:
    """Write rows and a manifest atomically; never leave a half-written pair."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in result["records"])
    payload = lines.encode("utf-8")
    temp = path.with_name("." + path.name + ".incoming")
    temp.write_bytes(payload)
    temp.replace(path)
    manifest = {
        "importer_version": IMPORTER_VERSION,
        "importer": "tools/import_open_math_dataset.py",
        "rows": result["kept"],
        "bytes": len(payload),
        "dataset_sha256": sha256_of(payload),
        "rejected": dict(sorted(result["rejected"].items(), key=lambda kv: -kv[1])),
        "validation": "arithmetic_annotations_verified",
        "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **manifest_extra,
    }
    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import open-source maths rows that can be independently verified."
    )
    parser.add_argument("--source", default="gsm8k", choices=sorted(SOURCES))
    parser.add_argument("--limit", type=int, default=2000, help="max verified rows to keep")
    parser.add_argument("--commit", default="", help="pin to a commit SHA (default: resolve the source branch)")
    parser.add_argument("--ref", default="", help="branch to resolve when not pinning a SHA")
    parser.add_argument("--from-file", default="", help="read a local JSONL instead of fetching")
    parser.add_argument("--out", default="", help="output JSONL path")
    parser.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = parser.parse_args(argv)

    config = SOURCES[args.source]
    out = Path(args.out) if args.out else Path("data") / "external" / f"{args.source}.jsonl"

    try:
        if args.from_file:
            raw = Path(args.from_file).read_bytes()
            commit = args.commit or "local-file"
        else:
            commit = resolve_commit(config["repo"], args.commit or args.ref or config.get("ref", "master"))
            raw = fetch_member(config["repo"], commit, config["member"])
    except (ImportError_, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    rows = load_rows(raw, args.source)
    result = build_records(rows, source=args.source, commit=commit, limit=args.limit)
    extra = {
        "source": args.source,
        "repo": config["repo"],
        "commit": commit,
        "member": config["member"],
        "source_sha256": sha256_of(raw),
        "source_rows": len(rows),
        "license": config["license"],
        "attribution": config["attribution"],
        "homepage": config["homepage"],
    }
    if args.dry_run:
        summary = {key: value for key, value in extra.items() if key != "member"}
        summary.update({"source_rows": len(rows), "kept": result["kept"],
                        "rejected": dict(sorted(result["rejected"].items(), key=lambda kv: -kv[1])),
                        "kept_ratio": round(result["kept"] / len(rows), 4) if rows else None})
        print(json.dumps(summary, indent=2))
        return 0

    manifest = write_dataset(out, result, extra)
    print(json.dumps({"written": str(out), "rows": manifest["rows"],
                      "dataset_sha256": manifest["dataset_sha256"],
                      "kept_ratio": round(manifest["rows"] / len(rows), 4) if rows else None,
                      "rejected": manifest["rejected"]}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
