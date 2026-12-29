"""Zero-leakage CVE miner using GitHub Security Advisories with incremental JSONL saving & repo diversity."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Iterable
import httpx
from rich.console import Console
from open_glasswing.data.schemas import CVEInstance, Language, SplitName
from open_glasswing.prompts import is_test_file

console = Console()

ECOSYSTEM_TO_LANG: dict[str, Language] = {
    "pip": "python",
    "npm": "javascript",
    "go": "go",
}

DEFAULT_TEST_COMMANDS: dict[Language, str] = {
    "python": "pytest -q",
    "javascript": "npm test -- --watchAll=false",
    "go": "go test ./...",
}

GITHUB_COMMIT_RE = re.compile(
    r"https?://github\.com/(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)/commit/(?P<sha>[0-9a-f]{7,40})"
)


def load_patcheval_blocklist(hf_token: str = "") -> set[str]:
    """Load all CVE IDs from ByteDance/PatchEval so training NEVER overlaps eval."""
    blocked: set[str] = set()
    try:
        from datasets import load_dataset

        kwargs = {"token": hf_token} if hf_token else {}
        ds = load_dataset("ByteDance/PatchEval", **kwargs)
        for split_name in ds.keys():
            for row in ds[split_name]:
                for key in ("cve_id", "cve", "id"):
                    val = row.get(key)
                    if isinstance(val, str) and val.upper().startswith("CVE-"):
                        blocked.add(val.upper())
        console.print(f"[green]Loaded {len(blocked)} PatchEval CVE IDs into exclusion blocklist.[/green]")
    except Exception as exc:
        console.print(
            f"[yellow]Warning: Could not fetch ByteDance/PatchEval blocklist ({exc}).[/yellow]"
        )
    return blocked


def _build_file_diff(filename: str, patch: str) -> str:
    return f"diff --git a/{filename} b/{filename}\n--- a/{filename}\n+++ b/{filename}\n{patch}\n"


def _safe_get(client: httpx.Client, url: str, params: dict | None = None, timeout: float = 20.0) -> httpx.Response | None:
    for attempt in range(2):
        try:
            return client.get(url, params=params, timeout=timeout)
        except httpx.HTTPError:
            if attempt == 1:
                return None
    return None


def _fetch_raw_file(client: httpx.Client, owner: str, repo: str, ref: str, path: str) -> str:
    url = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{path}"
    resp = _safe_get(client, url, timeout=15.0)
    if resp is not None and resp.status_code == 200 and len(resp.text) <= 80_000:
        return resp.text
    return ""


MONOREPO_SKIP_LIST: set[str] = {
    "grafana/grafana",
    "argoproj/argo-cd",
    "kubernetes/kubernetes",
    "moby/moby",
    "ansible/ansible",
    "tensorflow/tensorflow",
    "pytorch/pytorch",
    "chromium/chromium",
    "llvm/llvm-project",
    "hashicorp/vault",
    "elastic/kibana",
    "gitlabhq/gitlabhq",
    "mattermost/mattermost",
    "mattermost/mattermost-server",
    "home-assistant/core",
    "nextcloud/server",
}


def mine_github_advisories(
    split: SplitName = "train",
    max_items: int = 200,
    github_token: str = "",
    hf_token: str = "",
    ecosystems: Iterable[str] = ("pip", "npm", "go"),
    max_code_files: int = 6,
    max_diff_lines: int = 350,
    max_per_repo: int = 3,
    exclude_instance_ids: set[str] | None = None,
    output_path: Path | None = None,
) -> list[CVEInstance]:
    """Mine real CVE fix commits with BOTH production fixes and regression tests.

    Features:
      - Strict zero-leakage blocklist against ByteDance/PatchEval (train split)
      - Balanced quota across pip / npm / go + max_per_repo cap for diversity
      - Skips giant slow monorepos that timeout during RL rollouts
      - Resilient HTTP timeouts & incremental JSONL flushing so progress is never lost
    """
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "open-glasswing-miner/0.1",
    }
    if github_token and "your_" not in github_token:
        headers["Authorization"] = f"Bearer {github_token}"

    blocklist = load_patcheval_blocklist(hf_token=hf_token) if split == "train" else set()
    skip_ids = set(exclude_instance_ids or set())
    published_filter = "<2025-01-01" if split == "train" else "2026-10-01..2026-12-31"

    eco_list = list(ecosystems)
    per_eco_target = max(1, (max_items + len(eco_list) - 1) // len(eco_list))

    instances: list[CVEInstance] = []
    seen_commits: set[str] = set()
    repo_counts: Counter[str] = Counter()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("", encoding="utf-8")

    with httpx.Client(headers=headers, follow_redirects=True, timeout=20.0) as client:
        for eco in eco_list:
            if len(instances) >= max_items:
                break
            lang = ECOSYSTEM_TO_LANG[eco]
            eco_collected = 0
            url: str | None = "https://api.github.com/advisories"
            params: dict[str, str | int] | None = {
                "ecosystem": eco,
                "type": "reviewed",
                "published": published_filter,
                "per_page": 100,
            }
            console.print(
                f"[cyan]Mining {eco} ({lang}) advisories for split={split} "
                f"(target={per_eco_target}, filter={published_filter})...[/cyan]"
            )

            pages_fetched = 0
            while url and eco_collected < per_eco_target and len(instances) < max_items and pages_fetched < 25:
                resp = _safe_get(client, url, params=params, timeout=25.0)
                params = None
                pages_fetched += 1
                if resp is None:
                    console.print(f"  [yellow]Skipping page {pages_fetched} due to transient timeout.[/yellow]")
                    break
                if resp.status_code == 403:
                    console.print("[red]GitHub API rate limit reached.[/red]")
                    return instances
                if resp.status_code != 200:
                    break
                advisories = resp.json()
                if not advisories:
                    break

                for adv in advisories:
                    if eco_collected >= per_eco_target or len(instances) >= max_items:
                        break
                    cve_id = (adv.get("cve_id") or "").upper()
                    ghsa_id = adv.get("ghsa_id") or ""
                    if cve_id and cve_id in blocklist:
                        continue

                    refs = adv.get("references") or []
                    commit_match = None
                    for ref_url in refs:
                        if isinstance(ref_url, str):
                            m = GITHUB_COMMIT_RE.search(ref_url)
                            if m:
                                commit_match = m
                                break
                    if not commit_match:
                        continue

                    owner = commit_match.group("owner")
                    repo = commit_match.group("repo")
                    repo_key = f"{owner}/{repo}".lower()
                    if repo_key in MONOREPO_SKIP_LIST:
                        continue
                    if repo_counts[repo_key] >= max_per_repo:
                        continue

                    sha = commit_match.group("sha")
                    inst_id = f"{owner}__{repo}__{sha[:10]}"
                    if inst_id in skip_ids:
                        continue
                    commit_key = f"{repo_key}@{sha}"
                    if commit_key in seen_commits:
                        continue
                    seen_commits.add(commit_key)

                    c_resp = _safe_get(client, f"https://api.github.com/repos/{owner}/{repo}/commits/{sha}")
                    if c_resp is None or c_resp.status_code != 200:
                        continue
                    c_data = c_resp.json()
                    parents = c_data.get("parents") or []
                    if not parents:
                        continue
                    base_sha = parents[0]["sha"]
                    files = c_data.get("files") or []

                    code_diffs: list[str] = []
                    test_diffs: list[str] = []
                    code_paths: list[str] = []
                    test_paths: list[str] = []
                    total_changes = 0

                    for f in files:
                        fname = f.get("filename") or ""
                        patch = f.get("patch") or ""
                        if not fname or not patch:
                            continue
                        if is_test_file(fname):
                            test_paths.append(fname)
                            test_diffs.append(_build_file_diff(fname, patch))
                        else:
                            code_paths.append(fname)
                            code_diffs.append(_build_file_diff(fname, patch))
                            total_changes += int(f.get("changes") or 0)

                    if not code_paths or not test_paths:
                        continue
                    if len(code_paths) > max_code_files or total_changes > max_diff_lines:
                        continue

                    source_files: dict[str, str] = {}
                    for path in code_paths:
                        content = _fetch_raw_file(client, owner, repo, base_sha, path)
                        if content:
                            source_files[path] = content
                    if not source_files:
                        continue

                    cwe_ids = [
                        c.get("cwe_id")
                        for c in (adv.get("cwes") or [])
                        if isinstance(c, dict) and c.get("cwe_id")
                    ]
                    summary = (adv.get("summary") or "") + "\n" + (adv.get("description") or "")
                    instance = CVEInstance(
                        instance_id=f"{owner}__{repo}__{sha[:10]}",
                        cve_id=cve_id,
                        ghsa_id=ghsa_id,
                        cwe_ids=cwe_ids,
                        language=lang,
                        repo_url=f"https://github.com/{owner}/{repo}",
                        base_commit=base_sha,
                        fix_commit=sha,
                        published_at=adv.get("published_at") or "",
                        advisory_summary=summary.strip()[:2500],
                        source_files=source_files,
                        test_files=test_paths,
                        test_patch="\n".join(test_diffs),
                        gold_code_patch="\n".join(code_diffs),
                        test_command=DEFAULT_TEST_COMMANDS[lang],
                        split=split,
                    )
                    instances.append(instance)
                    eco_collected += 1
                    repo_counts[repo_key] += 1
                    if output_path is not None:
                        with output_path.open("a", encoding="utf-8") as fh:
                            fh.write(instance.model_dump_json() + "\n")
                    console.print(
                        f"  [+] ({len(instances)}/{max_items} | {lang}:{eco_collected}/{per_eco_target}) "
                        f"{instance.instance_id} [{cve_id or ghsa_id}] code={len(code_paths)} tests={len(test_paths)}",
                        soft_wrap=True,
                    )

                link_header = resp.headers.get("Link", "")
                next_match = re.search(r'<([^>]+)>;\s*rel="next"', link_header)
                url = next_match.group(1) if next_match else None

    return instances


def save_instances_jsonl(instances: list[CVEInstance], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for inst in instances:
            fh.write(inst.model_dump_json() + "\n")


def load_instances_jsonl(input_path: Path) -> list[CVEInstance]:
    items: list[CVEInstance] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(CVEInstance.model_validate_json(line))
    return items
