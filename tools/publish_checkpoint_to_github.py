"""Publish a trained checkpoint to a GitHub release.

The owner asked for Drive -> GitHub sync, which means the weights become
public. That decision is explicit: this module does nothing unless a token is
available and it says loudly what it is about to do.

Design notes
------------
* GitHub *releases* are used, not git. A checkpoint is ~750 MB; git rejects
  files over 100 MB, releases accept up to 2 GB per asset and keep the
  repository small.
* The release is rolling: one tag (default ``brain-latest``) whose assets are
  replaced each session, so the repo does not accumulate hundreds of gigabytes.
* Stdlib only (urllib), so it works in Colab, CI and a bare sandbox.
* The token is never printed, never written to disk, and never returned.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.github.com"
UPLOADS = "https://uploads.github.com"
MAX_ASSET_BYTES = 2 * 1024 ** 3  # GitHub hard limit per release asset
TOKEN_ENV = "GITHUB_TOKEN"

PUBLIC_WARNING = (
    "GitHub publishing is ON: checkpoints uploaded as release assets are PUBLIC "
    "and anyone can download your model weights."
)


def resolve_token(env=None, userdata=None) -> str | None:
    """Find a token without ever accepting one from a user-facing prompt.

    Order: environment variable, then Colab's secret store when available.
    """
    env = os.environ if env is None else env
    token = (env.get(TOKEN_ENV) or "").strip()
    if token:
        return token
    if userdata is not None:
        try:
            found = userdata(TOKEN_ENV)
        except Exception:
            return None
        return (found or "").strip() or None
    try:  # pragma: no cover - only inside Colab
        from google.colab import userdata as colab_userdata  # type: ignore

        return (colab_userdata.get(TOKEN_ENV) or "").strip() or None
    except Exception:
        return None


def _call(opener, method, url, token, *, data=None, headers=None, timeout=120):
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Authorization", "Bearer " + token)
    request.add_header("Accept", "application/vnd.github+json")
    request.add_header("X-GitHub-Api-Version", "2022-11-28")
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read()
            return response.status, (json.loads(body) if body else {})
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return 404, {}
        raise


def _release_for_tag(opener, repo, tag, token):
    status, payload = _call(opener, "GET", f"{API}/repos/{repo}/releases/tags/{tag}", token)
    if status == 404:
        return None
    return payload


def _create_release(opener, repo, tag, token, body):
    status, payload = _call(
        opener, "POST", f"{API}/repos/{repo}/releases", token,
        data=json.dumps({
            "tag_name": tag,
            "name": "ULTRON brain — " + tag,
            "body": body,
            "draft": False,
            "prerelease": False,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    if status not in (200, 201):
        raise RuntimeError(f"release creation failed with status {status}")
    return payload


def _delete_asset(opener, repo, asset_id, token):
    _call(opener, "DELETE", f"{API}/repos/{repo}/releases/assets/{asset_id}", token)


def _upload_asset(opener, repo, release_id, path: Path, token, timeout=1800):
    size = path.stat().st_size
    if size > MAX_ASSET_BYTES:
        raise ValueError(
            f"{path.name} is {size} bytes, above GitHub's {MAX_ASSET_BYTES} byte asset limit"
        )
    with path.open("rb") as handle:
        status, payload = _call(
            opener, "POST",
            f"{UPLOADS}/repos/{repo}/releases/{release_id}/assets?name={path.name}",
            token, data=handle,
            headers={"Content-Type": "application/octet-stream",
                     "Content-Length": str(size)},
            timeout=timeout,
        )
    if status not in (200, 201):
        raise RuntimeError(f"asset upload failed for {path.name} with status {status}")
    return {"name": path.name, "bytes": size, "url": payload.get("browser_download_url")}


def publish_checkpoint(
    checkpoint_path,
    *,
    repo: str,
    tag: str = "brain-latest",
    token: str | None = None,
    extra_files=(),
    body: str = "",
    opener=None,
    log=print,
    dry_run: bool = False,
) -> dict:
    """Replace the rolling release assets with this checkpoint and its metadata.

    Returns a summary dict. Raises on real failures; the caller is expected to
    wrap this so a publishing failure never masks a successful training run.
    """
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    if checkpoint.stat().st_size > MAX_ASSET_BYTES:
        raise ValueError(
            f"{checkpoint.name} exceeds GitHub's {MAX_ASSET_BYTES} byte asset limit"
        )
    if not repo or "/" not in repo:
        raise ValueError("repo must look like 'owner/name'")

    files = [checkpoint] + [Path(item) for item in extra_files]
    for item in files:
        if not item.is_file():
            raise FileNotFoundError(f"file to publish not found: {item}")

    summary = {
        "status": "pending",
        "repo": repo,
        "tag": tag,
        "files": [{"name": item.name, "bytes": item.stat().st_size} for item in files],
        "public_warning": PUBLIC_WARNING,
    }
    if dry_run:
        summary["status"] = "dry-run"
        return summary

    token = token or resolve_token()
    if not token:
        summary["status"] = "skipped"
        summary["reason"] = (
            f"no {TOKEN_ENV} available; add it to Colab secrets (key icon in the "
            "left sidebar) or the environment to publish weights"
        )
        log("GitHub publish skipped: " + summary["reason"])
        return summary

    opener = opener or urllib.request.build_opener()
    log(PUBLIC_WARNING)

    release = _release_for_tag(opener, repo, tag, token)
    if release is None:
        release = _create_release(opener, repo, tag, token, body or "Rolling ULTRON checkpoint.")
        log(f"created release {tag}")
    release_id = release["id"]
    summary["release_url"] = release.get("html_url")

    existing = {asset["name"]: asset["id"] for asset in release.get("assets", [])}
    for item in files:
        if item.name in existing:
            _delete_asset(opener, repo, existing[item.name], token)
            log(f"replaced previous asset {item.name}")

    summary["uploaded"] = [
        _upload_asset(opener, repo, release_id, item, token) for item in files
    ]
    summary["status"] = "published"
    log(f"published {len(files)} asset(s) to {repo} release {tag}")
    return summary
