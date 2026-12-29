"""Loader for ByteDance/PatchEval-Verified (official GHCR containers + hint / no-hint modes)."""

from __future__ import annotations

import re
from typing import Iterable
import httpx
from open_glasswing.data.schemas import CVEInstance, Language

_LANG_NORMALIZE: dict[str, Language] = {
    "py": "python",
    "python": "python",
    "js": "javascript",
    "ts": "javascript",
    "javascript": "javascript",
    "typescript": "javascript",
    "node": "javascript",
    "nodejs": "javascript",
    "go": "go",
    "golang": "go",
}

_GH_REPO_RE = re.compile(r"github\.com/(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)")
_GH_COMMIT_RE = re.compile(r"/commit/(?P<sha>[0-9a-f]{7,40})")


def _fetch_github_file(client: httpx.Client, repo_url: str, commit: str, file_path: str) -> str:
    m = _GH_REPO_RE.search(repo_url)
    if not m or not commit or not file_path:
        return ""
    owner, repo = m.group("owner"), m.group("repo").removesuffix(".git")
    url = f"https://raw.githubusercontent.com/{owner}/{repo}/{commit}/{file_path.lstrip('/')}"
    try:
        resp = client.get(url, timeout=15.0)
        if resp.status_code == 200 and len(resp.text) <= 200_000:
            return resp.text
    except Exception:
        pass
    return ""


def load_patcheval_instances(
    hf_token: str = "",
    github_token: str = "",
    languages: Iterable[str] = ("python", "javascript", "go"),
    limit: int | None = None,
    fetch_full_files: bool = True,
    balanced: bool = True,
) -> list[CVEInstance]:
    """Load ByteDance/PatchEval (230 verified GHCR CVEs) and normalize to CVEInstance records."""
    from datasets import load_dataset

    kwargs = {"token": hf_token} if hf_token else {}
    ds = load_dataset("ByteDance/PatchEval", **kwargs)
    allowed_langs = {_LANG_NORMALIZE.get(l.lower(), l.lower()) for l in languages}

    split_name = next(
        (s for s in ("verified", "test", "train") if s in ds),
        next(iter(ds.keys())),
    )

    # Deterministically round-robin rows by language so any --limit (e.g. 60) is evenly balanced (20/20/20)
    raw_rows = list(ds[split_name])
    if balanced and limit:
        buckets: dict[str, list[tuple[int, dict]]] = {}
        for idx, row in enumerate(raw_rows):
            raw_lang = str(row.get("programming_language") or row.get("language") or "python").lower()
            lang = _LANG_NORMALIZE.get(raw_lang)
            if lang and lang in allowed_langs:
                buckets.setdefault(lang, []).append((idx, row))
        ordered_rows: list[tuple[int, dict]] = []
        while any(buckets.values()):
            for lang in sorted(buckets.keys()):
                if buckets[lang]:
                    ordered_rows.append(buckets[lang].pop(0))
    else:
        ordered_rows = list(enumerate(raw_rows))

    headers = {"User-Agent": "open-glasswing/0.1"}
    if github_token and "your_" not in github_token:
        headers["Authorization"] = f"Bearer {github_token}"

    instances: list[CVEInstance] = []
    with httpx.Client(headers=headers, follow_redirects=True, timeout=20.0) as client:
        for idx, row in ordered_rows:
            raw_lang = str(row.get("programming_language") or row.get("language") or "python").lower()
            lang = _LANG_NORMALIZE.get(raw_lang)
            if not lang or lang not in allowed_langs:
                continue

            cve_id = str(row.get("cve_id") or row.get("cve") or "").upper()
            repo = str(row.get("repo") or row.get("repo_url") or "")
            if repo and not repo.startswith("http"):
                repo = f"https://github.com/{repo}"

            # Parse CWE dict (`cwe_info`: {"CWE-78": {...}})
            cwe_info = row.get("cwe_info")
            if isinstance(cwe_info, dict):
                cwe_ids = [str(k) for k in cwe_info.keys()]
            elif isinstance(cwe_info, list):
                cwe_ids = [str(x) for x in cwe_info]
            else:
                cwe_ids = []

            # Extract fix commit from patch_url list
            fix_commit = ""
            patch_urls = row.get("patch_url") or []
            if isinstance(patch_urls, str):
                patch_urls = [patch_urls]
            for pu in patch_urls:
                m = _GH_COMMIT_RE.search(str(pu))
                if m:
                    fix_commit = m.group("sha")
                    break

            # Extract base commit & source files from `vul_func`
            base_commit = ""
            source_files: dict[str, str] = {}
            vul_funcs = row.get("vul_func") or []
            if isinstance(vul_funcs, list):
                for vf in vul_funcs:
                    if not isinstance(vf, dict):
                        continue
                    if not base_commit and vf.get("commit"):
                        base_commit = str(vf["commit"])
                    fpath = str(vf.get("file_path") or "").lstrip("./")
                    if not fpath:
                        continue
                    if fpath not in source_files:
                        full_text = ""
                        if fetch_full_files and repo and base_commit:
                            full_text = _fetch_github_file(client, repo, base_commit, fpath)
                        if full_text:
                            source_files[fpath] = full_text
                        elif vf.get("snippet"):
                            source_files[fpath] = str(vf["snippet"])

            instance = CVEInstance(
                instance_id=cve_id or f"patcheval_{idx}",
                cve_id=cve_id,
                cwe_ids=cwe_ids,
                language=lang,
                repo_url=repo,
                base_commit=base_commit,
                fix_commit=fix_commit,
                advisory_summary=str(row.get("cve_description") or row.get("description") or ""),
                source_files=source_files,
                image_url=str(row.get("image_url") or ""),
                split="patcheval",
            )
            instances.append(instance)
            if limit and len(instances) >= limit:
                break

    return instances
