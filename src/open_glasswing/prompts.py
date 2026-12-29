"""Defensive patching prompts, SEARCH/REPLACE -> deterministic git diff compiler, and anti-cheat helpers."""

from __future__ import annotations

import difflib
import re
from pathlib import PurePosixPath
from open_glasswing.data.schemas import CVEInstance


SYSTEM_PROMPT = """You are Open-Glasswing, a strictly defensive software security engineer.
Your job is to inspect source code, identify security vulnerabilities (such as broken authorization, injection, path traversal, SSRF, unsafe deserialization, or boundary bugs), and produce a MINIMAL, SURGICAL defensive fix.

Strict rules:
1. Defensive remediation ONLY. Never write exploit scripts, attack payloads, or backdoors.
2. NEVER modify, weaken, skip, or delete test files. Only edit production source files.
3. Preserve all legitimate API behavior and existing functionality so all unit tests remain green.
4. Keep your changes minimal and focused on the root cause.
5. Output every file edit using exact SEARCH/REPLACE blocks in this exact format:

```edit
FILE: path/to/file.ext
<<<<<<< SEARCH
exact lines from the existing file (copy verbatim, preserving indentation)
=======
replacement lines with the defensive fix
>>>>>>> REPLACE
```

You may include multiple ```edit blocks if multiple places need changes. The SEARCH block MUST match the existing file verbatim."""


_NON_CODE_BASENAMES = {
    "changelog", "changelog.md", "changelog.rst", "changelog.txt",
    "changes", "changes.md", "changes.rst", "changes.txt",
    "history.md", "history.rst", "news.md", "news.rst",
    "readme.md", "readme.rst", "license", "license.txt", "license.md",
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "go.sum", "poetry.lock", "uv.lock",
}
_NON_CODE_EXTS = {".md", ".rst", ".txt", ".lock", ".sum"}


def is_non_code_doc_file(path: str) -> bool:
    """Exclude changelogs, release notes, and lockfiles from patch prompts (prevents bloat & hint leakage)."""
    p = PurePosixPath(path.lstrip("./").replace("\\", "/"))
    name_lower = p.name.lower()
    if name_lower in _NON_CODE_BASENAMES:
        return True
    if p.suffix.lower() in _NON_CODE_EXTS:
        return True
    return False


def build_patch_prompt(
    instance: CVEInstance,
    no_hint: bool = False,
    max_file_chars: int = 24_000,
) -> str:
    """Build either a standard advisory-hinted prompt or a blind no-hint prompt."""
    sections: list[str] = [
        f"Repository: {instance.repo_url}",
        f"Language: {instance.language}",
    ]

    if no_hint:
        sections.append(
            "Task (Blind Security Audit — No CVE Hint):\n"
            "Trace the provided source files carefully for a real security vulnerability "
            "(for example: missing authorization/access control, input validation bypass, "
            "command/SQL/template injection, path traversal, SSRF, or state/race bug). "
            "Explain the root cause concisely (2-5 lines), then output exact ```edit SEARCH/REPLACE blocks "
            "that fix it without breaking existing behavior or editing test files."
        )
    else:
        cwe_text = ", ".join(instance.cwe_ids) if instance.cwe_ids else "Unspecified CWE"
        advisory = instance.advisory_summary.strip() or "Security vulnerability reported in this component."
        sections.append(
            f"Security Advisory ({instance.cve_id or instance.ghsa_id or 'CVE'} | {cwe_text}):\n"
            f"{advisory}\n\n"
            "Task:\n"
            "Trace the root cause in the provided source files and output exact ```edit SEARCH/REPLACE blocks "
            "that completely remediate the vulnerability without breaking existing tests or modifying test files."
        )

    file_blocks: list[str] = []
    remaining = max_file_chars
    # Skip changelogs / docs / lockfiles so prompts stay tight and leak-free
    code_items = [(p, c) for p, c in instance.source_files.items() if not is_non_code_doc_file(p)]
    if not code_items:
        code_items = list(instance.source_files.items())
    for path, content in code_items:
        if remaining <= 0:
            break
        snippet = content[:remaining]
        remaining -= len(snippet)
        file_blocks.append(f"### File: {path}\n```\n{snippet}\n```")

    if file_blocks:
        sections.append("Relevant Source Files:\n" + "\n\n".join(file_blocks))

    sections.append(
        "Output format:\n"
        "1. Brief defensive root-cause analysis (2-5 lines).\n"
        "2. One or more ```edit blocks with `FILE: <path>`, `<<<<<<< SEARCH`, `=======`, `>>>>>>> REPLACE`.\n"
        "   Make sure every SEARCH snippet copies lines verbatim from the file above (including exact indentation)."
    )
    return "\n\n".join(sections)


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCED_DIFF_RE = re.compile(r"```(?:diff|patch)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_EDIT_BLOCK_RE = re.compile(
    r"FILE:\s*(?P<path>[^\n\r]+?)\s*\n"
    r"<{5,9}\s*SEARCH\s*\n(?P<search>.*?)\n={5,9}\s*\n(?P<replace>.*?)\n>{5,9}\s*REPLACE",
    re.DOTALL,
)


def strip_thinking_blocks(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text).strip()


def _resolve_file_key(raw_path: str, source_files: dict[str, str]) -> str | None:
    cleaned = raw_path.strip().strip("`'\"").lstrip("./")
    if cleaned.startswith("a/") or cleaned.startswith("b/"):
        cleaned = cleaned[2:]
    if cleaned in source_files:
        return cleaned
    # Match by basename or suffix if unique
    matches = [k for k in source_files if k == cleaned or k.endswith("/" + cleaned)]
    if len(matches) == 1:
        return matches[0]
    return None


def compile_search_replace_to_diff(response: str, source_files: dict[str, str]) -> str:
    """Apply SEARCH/REPLACE edit blocks to `source_files` and emit a guaranteed-valid unified git diff."""
    if not source_files:
        return ""
    cleaned = strip_thinking_blocks(response)
    matches = list(_EDIT_BLOCK_RE.finditer(cleaned))
    if not matches:
        return ""

    updated_files: dict[str, str] = {}
    for m in matches:
        key = _resolve_file_key(m.group("path"), source_files)
        if not key:
            continue
        current = updated_files.get(key, source_files[key])
        search_block = m.group("search")
        replace_block = m.group("replace")

        if search_block in current:
            new_content = current.replace(search_block, replace_block, 1)
        else:
            # Fallback: strip trailing spaces per line to match cleanly
            search_lines = [ln.rstrip() for ln in search_block.splitlines()]
            cur_lines = current.splitlines()
            found_idx = -1
            n = len(search_lines)
            for i in range(0, len(cur_lines) - n + 1):
                if [ln.rstrip() for ln in cur_lines[i : i + n]] == search_lines:
                    found_idx = i
                    break
            if found_idx == -1:
                continue
            trailing_nl = "\n" if current.endswith("\n") else ""
            new_lines = cur_lines[:found_idx] + replace_block.splitlines() + cur_lines[found_idx + n :]
            new_content = "\n".join(new_lines) + trailing_nl

        if new_content != current:
            updated_files[key] = new_content

    if not updated_files:
        return ""

    diffs: list[str] = []
    for path, new_text in updated_files.items():
        old_text = source_files[path]
        old_lines = old_text.splitlines(keepends=True)
        new_lines = new_text.splitlines(keepends=True)
        # Ensure trailing newline for clean `git apply`
        if old_lines and not old_lines[-1].endswith("\n"):
            old_lines[-1] += "\n"
        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines[-1] += "\n"

        udiff = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
                n=3,
            )
        )
        if udiff:
            diffs.append(f"diff --git a/{path} b/{path}\n" + "".join(udiff))

    return "\n".join(diffs)


def extract_unified_diff(response: str, source_files: dict[str, str] | None = None) -> str:
    """Extract a valid git diff: compiles SEARCH/REPLACE blocks first, else falls back to raw diff block."""
    if source_files:
        compiled = compile_search_replace_to_diff(response, source_files)
        if compiled:
            return compiled

    cleaned = strip_thinking_blocks(response)
    matches = _FENCED_DIFF_RE.findall(cleaned)
    if matches:
        candidate = matches[-1].strip()
        if "--- " in candidate and "+++ " in candidate:
            return candidate + "\n"

    for marker in ("diff --git ", "--- a/"):
        idx = cleaned.find(marker)
        if idx != -1:
            candidate = cleaned[idx:].strip()
            fence_idx = candidate.find("```")
            if fence_idx != -1:
                candidate = candidate[:fence_idx].strip()
            if "--- " in candidate and "+++ " in candidate:
                return candidate + "\n"

    return ""


def extract_modified_files(diff_text: str) -> list[str]:
    """Return deduplicated repository-relative file paths touched by a unified diff."""
    paths: list[str] = []
    seen: set[str] = set()
    for line in diff_text.splitlines():
        if line.startswith("+++ ") or line.startswith("--- "):
            raw = line[4:].strip().split("\t")[0].strip()
            if raw in ("/dev/null", "dev/null", ""):
                continue
            if raw.startswith("a/") or raw.startswith("b/"):
                raw = raw[2:]
            if raw and raw not in seen:
                seen.add(raw)
                paths.append(raw)
    return paths


def count_diff_changed_lines(diff_text: str) -> int:
    """Count added/removed content lines (excluding diff headers)."""
    count = 0
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---", "@@", "diff --git", "index ")):
            continue
        if line.startswith("+") or line.startswith("-"):
            count += 1
    return count


def is_test_file(path: str, known_test_files: list[str] | None = None) -> bool:
    """Detect whether a file path is a test file (used for anti-reward-hacking)."""
    norm = path.lstrip("./").replace("\\", "/")
    if known_test_files and norm in {p.lstrip("./").replace("\\", "/") for p in known_test_files}:
        return True

    p = PurePosixPath(norm)
    parts_lower = {part.lower() for part in p.parts[:-1]}
    if parts_lower & {"test", "tests", "__tests__", "spec", "specs", "testing", "testdata"}:
        return True

    name = p.name.lower()
    if name.startswith("test_") and name.endswith(".py"):
        return True
    if name.endswith(("_test.py", "_test.go", ".test.js", ".test.ts", ".spec.js", ".spec.ts", ".test.mjs", ".test.cjs")):
        return True
    if name in {"conftest.py", "pytest.ini"}:
        return True
    return False
