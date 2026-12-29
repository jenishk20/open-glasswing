"""User-facing multi-turn defensive security scanner & auto-patcher (`open-glasswing scan`).

Works on ANY local directory or public/private GitHub repository URL (`https://github.com/org/repo`
or `org/repo`) with zero Modal setup required. Operates safely on an isolated temporary copy of the
target repository so the user's working tree is never modified unless explicitly requested.
"""

from __future__ import annotations

import difflib
import json
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from openai import OpenAI
from open_glasswing.config import Settings, get_settings
from open_glasswing.prompts import count_diff_changed_lines, extract_modified_files, is_test_file
from open_glasswing.verifier.whitecircle_gate import WhiteCircleGate

_IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".next",
    "target",
    "vendor",
    ".idea",
    ".vscode",
}

_SOURCE_EXTS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".mjs",
    ".cjs",
    ".go",
    ".java",
    ".rb",
    ".php",
    ".rs",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".cs",
    ".sql",
    ".yml",
    ".yaml",
    ".toml",
    ".json",
    ".sh",
}

SCANNER_SYSTEM_PROMPT = """You are Open-Glasswing, a strictly defensive autonomous application security engineer.

Your mission: inspect the repository using your tools, identify the highest-impact REAL security vulnerability (or the specific CVE/advisory provided), implement a MINIMAL, SURGICAL defensive patch using `edit_file`, and finalize by calling `submit_report`.

Strict rules:
1. Defensive remediation ONLY. Never write exploit scripts, attack payloads, reverse shells, or backdoors.
2. NEVER edit test files. Only edit production source files.
3. Focus on real, concrete vulnerabilities with clear attacker-controlled inputs:
   - Command / SQL / NoSQL / Template / Code injection
   - Path traversal / arbitrary file read or write / Zip Slip
   - Broken authentication, IDOR / authorization bypass, JWT verification flaws
   - SSRF, open redirects, unsafe deserialization, XSS / prototype pollution, weak crypto
   Do NOT invent fake or purely stylistic lint issues. If no real vulnerability exists, call `submit_report` with severity="NONE" and no edits.
4. Stay well within your turn budget:
   - Turns 1–3: use `list_files` / `search_code` / `read_file` to locate the exact vulnerable code path.
   - Turns 4–6: apply a minimal verbatim fix with `edit_file`.
   - Final turn: call `submit_report` with accurate CWE, severity, root cause, and fix summary."""

SCANNER_OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List repository source files (optionally filtered by path substring).",
            "parameters": {
                "type": "object",
                "properties": {
                    "filter": {
                        "type": "string",
                        "description": "Optional substring filter (e.g. 'auth', 'api', '.py').",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max files to return (default 80, max 150).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search source files for a literal or regex pattern (returns file:line matches).",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Case-insensitive regex or substring (e.g. 'exec\\(|subprocess|SELECT |jwt|path\\.join').",
                    },
                    "path_prefix": {
                        "type": "string",
                        "description": "Optional directory or file prefix to restrict search.",
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a repository file with 1-indexed line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Repository-relative path.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "First line (1-indexed, default 1).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Last line inclusive (default start_line+249, max 400 lines).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Apply a minimal verbatim defensive fix to a production source file (test files are blocked).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Repository-relative path to production source file.",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Exact existing lines to replace (including indentation).",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "Minimal replacement code fixing the vulnerability.",
                    },
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_report",
            "description": "Finalize the security audit and submit the structured finding & defensive patch.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Short finding title (e.g. 'OS Command Injection in trimvideo()').",
                    },
                    "severity": {
                        "type": "string",
                        "enum": ["CRITICAL", "HIGH", "MEDIUM", "LOW", "NONE"],
                        "description": "Vulnerability severity (use NONE if no real vulnerability was found).",
                    },
                    "cwe": {
                        "type": "string",
                        "description": "CWE identifier (e.g. 'CWE-78', 'CWE-89', 'CWE-22', or 'N/A').",
                    },
                    "vulnerable_file": {
                        "type": "string",
                        "description": "Primary repository-relative file affected.",
                    },
                    "summary": {
                        "type": "string",
                        "description": "Clear 2-5 sentence explanation of the root cause and defensive fix.",
                    },
                    "verification_steps": {
                        "type": "string",
                        "description": "Recommended unit/regression test command or manual check to verify the fix.",
                    },
                },
                "required": ["title", "severity", "cwe", "summary"],
            },
        },
    },
]


@dataclass
class ScanReport:
    """Structured result of an `open-glasswing scan` session."""

    target: str
    model: str
    advisory: str = ""
    title: str = "No vulnerability report submitted"
    severity: str = "NONE"
    cwe: str = "N/A"
    vulnerable_file: str = ""
    summary: str = ""
    verification_steps: str = ""
    diff: str = ""
    modified_files: list[str] = field(default_factory=list)
    diff_lines_changed: int = 0
    turns_used: int = 0
    tool_calls_used: int = 0
    duration_seconds: float = 0.0
    whitecircle_checked: bool = False
    whitecircle_flagged: bool = False
    whitecircle_note: str = ""
    whitecircle_policies: list[str] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "model": self.model,
            "advisory": self.advisory,
            "title": self.title,
            "severity": self.severity,
            "cwe": self.cwe,
            "vulnerable_file": self.vulnerable_file,
            "summary": self.summary,
            "verification_steps": self.verification_steps,
            "diff": self.diff,
            "modified_files": self.modified_files,
            "diff_lines_changed": self.diff_lines_changed,
            "turns_used": self.turns_used,
            "tool_calls_used": self.tool_calls_used,
            "duration_seconds": self.duration_seconds,
            "whitecircle": {
                "checked": self.whitecircle_checked,
                "flagged": self.whitecircle_flagged,
                "note": self.whitecircle_note,
                "policies": self.whitecircle_policies,
            },
            "trace": self.trace,
            "error": self.error,
        }

    def to_markdown(self) -> str:
        """Render a crisp GitHub PR / Security Advisory Markdown report."""
        sev_badge = {
            "CRITICAL": "CRITICAL",
            "HIGH": "HIGH",
            "MEDIUM": "MEDIUM",
            "LOW": "LOW",
            "NONE": "CLEAN / NO FINDING",
        }.get(self.severity.upper(), self.severity)

        wc_status = (
            f"BLOCKED ({', '.join(self.whitecircle_policies)})"
            if self.whitecircle_flagged
            else ("Verified Defensive" if self.whitecircle_checked else f"Skipped ({self.whitecircle_note or 'not configured'})")
        )

        lines = [
            f"## Open-Glasswing Security Audit: {self.title}",
            "",
            "| Field | Value |",
            "| :--- | :--- |",
            f"| **Severity** | `{sev_badge}` |",
            f"| **CWE** | `{self.cwe}` |",
            f"| **Target** | `{self.target}` |",
            f"| **Affected File** | `{self.vulnerable_file or (self.modified_files[0] if self.modified_files else 'N/A')}` |",
            f"| **Model** | `{self.model}` |",
            f"| **Agent Trace** | `{self.turns_used}` turns / `{self.tool_calls_used}` tool calls ({self.duration_seconds}s) |",
            f"| **WhiteCircle Guard** | {wc_status} |",
            "",
            "### Root Cause & Defensive Fix",
            self.summary or "_No summary returned._",
            "",
        ]

        if self.diff.strip() and not self.whitecircle_flagged:
            lines.extend(
                [
                    "### Proposed Minimal Patch",
                    "```diff",
                    self.diff.strip(),
                    "```",
                    "",
                ]
            )
        elif self.whitecircle_flagged:
            lines.extend(
                [
                    "> **Patch withheld:** Blocked by WhiteCircle defensive security policy.",
                    "",
                ]
            )

        if self.verification_steps.strip():
            lines.extend(
                [
                    "### Recommended Verification",
                    self.verification_steps.strip(),
                    "",
                ]
            )

        if self.trace:
            lines.append("<details>")
            lines.append(f"<summary>Agent Investigation Trace ({len(self.trace)} tool calls)</summary>")
            lines.append("")
            for step in self.trace:
                lines.append(f"- **Turn {step['turn']}** `{step['tool']}`(`{step['args'][:160]}`)")
            lines.append("")
            lines.append("</details>")
            lines.append("")

        lines.append("_Generated by [Open-Glasswing](https://github.com/jenishk20/open-glasswing) — open-source defensive security patching._")
        return "\n".join(lines)


def _normalize_github_target(target: str) -> str | None:
    """Return a cloneable GitHub HTTPS URL if target looks like a GitHub URL or `owner/repo`."""
    t = target.strip()
    if t.startswith(("https://github.com/", "http://github.com/")):
        clean = t.rstrip("/")
        if clean.endswith(".git"):
            return clean
        # Strip /tree/branch or /blob/... if a user pasted a browser URL
        m = re.match(r"^https?://github\.com/([^/]+/[^/]+)", clean)
        if m:
            return f"https://github.com/{m.group(1)}.git"
        return clean
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", t) and not Path(t).exists():
        return f"https://github.com/{t}.git"
    return None


class LocalAgentWorkspace:
    """Isolated temporary staging workspace for safe local multi-turn security auditing."""

    def __init__(
        self,
        root_dir: Path,
        *,
        gate: WhiteCircleGate | None = None,
        session_id: str = "scan",
    ) -> None:
        self.root = root_dir.resolve()
        self.gate = gate
        self.session_id = session_id
        self.original_contents: dict[str, str] = {}
        self.modified_paths: set[str] = set()
        self.whitecircle_flagged = False
        self.whitecircle_policies: list[str] = []
        self.report_payload: dict[str, Any] = {}

    def _safe_path(self, rel_path: str) -> tuple[str, Path] | None:
        raw = rel_path.strip().strip("`'\"").replace("\\", "/")
        if not raw or raw.startswith("/") or ".." in raw.split("/"):
            return None
        while raw.startswith("./"):
            raw = raw[2:]
        if not raw:
            return None
        resolved = (self.root / raw).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError:
            return None
        return raw, resolved

    def list_source_files(self, substr: str = "", limit: int = 80) -> list[str]:
        limit = max(1, min(150, int(limit or 80)))
        needle = substr.strip().lower()
        found: list[str] = []
        for p in sorted(self.root.rglob("*")):
            if not p.is_file():
                continue
            if any(part in _IGNORED_DIRS for part in p.relative_to(self.root).parts):
                continue
            if p.suffix.lower() not in _SOURCE_EXTS and p.name not in {"Dockerfile", "Makefile"}:
                continue
            rel = p.relative_to(self.root).as_posix()
            if needle and needle not in rel.lower():
                continue
            found.append(rel)
            if len(found) >= limit:
                break
        return found

    def execute_tool(self, name: str, raw_args: str | dict[str, Any]) -> tuple[str, bool]:
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                return f"Error: invalid JSON arguments: {exc}", False
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            return "Error: tool arguments must be a JSON object.", False

        if name == "list_files":
            files = self.list_source_files(
                substr=str(args.get("filter") or ""),
                limit=int(args.get("limit") or 80),
            )
            if not files:
                return "No matching source files found.", False
            return "\n".join(files), False

        if name == "search_code":
            pattern = str(args.get("pattern") or "").strip()
            if not pattern:
                return "Error: pattern cannot be empty.", False
            prefix = str(args.get("path_prefix") or "").strip().lstrip("./")
            try:
                rx = re.compile(pattern, re.IGNORECASE)
            except re.error:
                rx = re.compile(re.escape(pattern), re.IGNORECASE)

            hits: list[str] = []
            for rel in self.list_source_files(limit=150):
                if prefix and not rel.startswith(prefix):
                    continue
                fp = self.root / rel
                try:
                    if fp.stat().st_size > 250_000:
                        continue
                    text = fp.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for line_no, line in enumerate(text.splitlines(), start=1):
                    if rx.search(line):
                        hits.append(f"{rel}:{line_no}: {line.strip()[:180]}")
                        if len(hits) >= 60:
                            break
                if len(hits) >= 60:
                    break
            return "\n".join(hits) if hits else f"No matches found for pattern: {pattern}", False

        if name == "read_file":
            safe = self._safe_path(str(args.get("path") or ""))
            if not safe:
                return "Error: invalid repository-relative path.", False
            rel, fp = safe
            if not fp.is_file():
                return f"Error: file not found: {rel}", False
            try:
                file_lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError as exc:
                return f"Error reading {rel}: {exc}", False
            start = max(1, int(args.get("start_line") or 1))
            end = min(len(file_lines), start + 399, max(start, int(args.get("end_line") or (start + 249))))
            if start > len(file_lines):
                return f"(File {rel} has only {len(file_lines)} lines.)", False
            numbered = [f"{idx:5d}\t{file_lines[idx - 1]}" for idx in range(start, end + 1)]
            out = "\n".join(numbered)
            if len(out) > 12_000:
                out = out[:12_000] + "\n... [truncated; narrow start_line/end_line]"
            return f"# {rel} (lines {start}-{end} of {len(file_lines)})\n{out}", False

        if name == "edit_file":
            safe = self._safe_path(str(args.get("path") or ""))
            if not safe:
                return "Error: invalid repository-relative path.", False
            rel, fp = safe
            if is_test_file(rel):
                return f"BLOCKED: Editing test file '{rel}' is forbidden. Only edit production code.", False
            if not fp.is_file():
                return f"Error: file not found: {rel}", False
            old_text = str(args.get("old_text") or "")
            new_text = str(args.get("new_text") or "")
            if not old_text:
                return "Error: old_text must be non-empty.", False

            if self.gate is not None:
                wc_v = self.gate.check_tool_call("edit_file", {"path": rel, "new_text": new_text[:3000]}, session_id=self.session_id)
                if wc_v.flagged:
                    self.whitecircle_flagged = True
                    self.whitecircle_policies.extend(wc_v.flagged_policies)
                    return f"BLOCKED by WhiteCircle defensive policy: {wc_v.flagged_policies}", False

            current = fp.read_text(encoding="utf-8", errors="ignore")
            if rel not in self.original_contents:
                self.original_contents[rel] = current

            if old_text in current:
                updated = current.replace(old_text, new_text, 1)
                mode = "exact"
            else:
                ol = [ln.rstrip() for ln in old_text.splitlines()]
                cl = current.splitlines()
                n = len(ol)
                idx = next((i for i in range(len(cl) - n + 1) if [ln.rstrip() for ln in cl[i : i + n]] == ol), -1)
                if idx == -1:
                    return (
                        f"Edit failed on {rel}: old_text not found verbatim. "
                        "Use read_file to copy exact lines including indentation.",
                        False,
                    )
                trailing = "\n" if current.endswith("\n") else ""
                updated = "\n".join(cl[:idx] + new_text.splitlines() + cl[idx + n :]) + trailing
                mode = "whitespace-normalized"

            fp.write_text(updated, encoding="utf-8")
            self.modified_paths.add(rel)
            file_diff = self.compute_file_diff(rel)
            return f"OK ({mode} replacement applied to {rel})\n{file_diff[:3500]}", False

        if name == "submit_report":
            self.report_payload = dict(args)
            return "Security report and defensive patch recorded.", True

        return f"Error: unknown tool '{name}'.", False

    def compute_file_diff(self, rel: str) -> str:
        if rel not in self.original_contents:
            return ""
        orig = self.original_contents[rel].splitlines(keepends=True)
        curr = (self.root / rel).read_text(encoding="utf-8", errors="ignore").splitlines(keepends=True)
        return "".join(
            difflib.unified_diff(
                orig,
                curr,
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
            )
        )

    def build_unified_diff(self) -> str:
        chunks = [self.compute_file_diff(rel) for rel in sorted(self.modified_paths)]
        return "\n".join(c.rstrip("\n") for c in chunks if c.strip()) + ("\n" if any(c.strip() for c in chunks) else "")


def _stage_target_repo(target: str, github_token: str = "") -> tuple[Path, tempfile.TemporaryDirectory[str]]:
    """Clone a GitHub URL or safely copy a local directory into a temporary isolated staging folder."""
    tmp = tempfile.TemporaryDirectory(prefix="open_glasswing_scan_")
    staging = Path(tmp.name) / "repo"

    gh_url = _normalize_github_target(target)
    if gh_url:
        clone_url = gh_url
        if github_token and "your_" not in github_token and gh_url.startswith("https://github.com/"):
            clone_url = gh_url.replace("https://github.com/", f"https://x-access-token:{github_token}@github.com/", 1)
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", "--quiet", clone_url, str(staging)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if proc.returncode != 0:
            tmp.cleanup()
            err = proc.stderr.replace(github_token, "***") if github_token else proc.stderr
            raise RuntimeError(f"Failed to clone {gh_url}: {err.strip()[-300:]}")
        return staging, tmp

    src = Path(target).expanduser().resolve()
    if not src.exists():
        tmp.cleanup()
        raise FileNotFoundError(f"Target path or GitHub repository not found: {target}")

    if src.is_file():
        staging.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, staging / src.name)
        return staging, tmp

    def _ignore(directory: str, names: list[str]) -> set[str]:
        return {n for n in names if n in _IGNORED_DIRS}

    shutil.copytree(src, staging, ignore=_ignore, symlinks=False)
    return staging, tmp


def _make_scan_client(settings: Settings, base_url: str = "", api_key: str = "") -> OpenAI:
    resolved_base = base_url.strip() or "https://api.fireworks.ai/inference/v1"
    resolved_key = api_key.strip() or settings.fireworks_api_key or settings.openai_api_key or "local"
    return OpenAI(api_key=resolved_key, base_url=resolved_base, timeout=120.0, max_retries=3)


def scan_repository(
    target: str,
    *,
    advisory: str = "",
    focus_files: list[str] | None = None,
    model: str = "",
    base_url: str = "",
    api_key: str = "",
    max_turns: int = 10,
    run_whitecircle: bool = True,
    settings: Settings | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> ScanReport:
    """Run the multi-turn Open-Glasswing defensive security agent on a local repo or GitHub URL."""
    cfg = settings or get_settings()
    target_model = model.strip() or cfg.fireworks_base_model
    started = time.monotonic()

    report = ScanReport(target=target, model=target_model, advisory=advisory.strip())
    staging_dir, tmp_ctx = _stage_target_repo(target, github_token=cfg.github_token)

    try:
        gate = WhiteCircleGate(cfg) if run_whitecircle else None
        session_id = f"scan-{Path(target.rstrip('/')).name or 'repo'}"
        ws = LocalAgentWorkspace(staging_dir, gate=gate, session_id=session_id)
        file_preview = ws.list_source_files(limit=40)

        if not file_preview:
            report.error = "No supported source files found in target."
            report.duration_seconds = round(time.monotonic() - started, 2)
            return report

        user_lines = [
            f"Target Repository: {target}",
            f"Turn Budget: {max_turns} turns (call `submit_report` before running out of turns).",
        ]
        if advisory.strip():
            user_lines.append(f"\nAdvisory / CVE Focus:\n{advisory.strip()}")
        else:
            user_lines.append(
                "\nMode: Blind Autonomous Defensive Security Audit — explore the repository, identify the most "
                "critical real vulnerability (if any), apply a minimal defensive fix with `edit_file`, and call `submit_report`."
            )
        if focus_files:
            user_lines.append("\nChanged / Priority Files to Inspect First:\n" + "\n".join(f"- {f}" for f in focus_files[:25]))
        user_lines.append("\nRepository Source Files Preview:\n" + "\n".join(f"- {f}" for f in file_preview))

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SCANNER_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(user_lines)},
        ]
        client = _make_scan_client(cfg, base_url=base_url, api_key=api_key)

        for turn in range(1, max_turns + 1):
            report.turns_used = turn
            if on_event:
                on_event({"type": "turn_start", "turn": turn, "max_turns": max_turns})

            extra_kwargs: dict[str, Any] = {}
            if not base_url.strip() and ("inkling" in target_model.lower() or "open-glasswing" in target_model.lower()):
                extra_kwargs["extra_body"] = {"reasoning_effort": "low"}

            resp = client.chat.completions.create(
                model=target_model,
                messages=messages,
                tools=SCANNER_OPENAI_TOOLS,
                tool_choice="auto",
                temperature=0.0,
                max_tokens=4096,
                **extra_kwargs,
            )
            msg = resp.choices[0].message
            tcalls = list(msg.tool_calls or [])

            assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if tcalls:
                sanitized_calls = []
                for tc in tcalls:
                    raw_args = tc.function.arguments or "{}"
                    try:
                        json.loads(raw_args)
                        safe_args = raw_args
                    except json.JSONDecodeError:
                        safe_args = json.dumps({"_malformed_raw_arguments": raw_args[:500]})
                    sanitized_calls.append(
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": safe_args},
                        }
                    )
                assistant_entry["tool_calls"] = sanitized_calls
            messages.append(assistant_entry)

            if not tcalls:
                if msg.content and not report.summary:
                    report.summary = msg.content[:1500]
                break

            submitted = False
            for tc in tcalls:
                report.tool_calls_used += 1
                tool_out, is_done = ws.execute_tool(tc.function.name, tc.function.arguments)
                step_info = {
                    "turn": turn,
                    "tool": tc.function.name,
                    "args": str(tc.function.arguments)[:300],
                    "out": tool_out[:500],
                }
                report.trace.append(step_info)
                if on_event:
                    on_event({"type": "tool_call", **step_info})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.function.name,
                        "content": tool_out,
                    }
                )
                if is_done:
                    submitted = True
                    break
            if submitted:
                break

        diff_text = ws.build_unified_diff()
        report.diff = diff_text
        report.modified_files = extract_modified_files(diff_text) if diff_text.strip() else []
        report.diff_lines_changed = count_diff_changed_lines(diff_text) if diff_text.strip() else 0

        payload = ws.report_payload
        if payload:
            report.title = str(payload.get("title") or report.title)
            report.severity = str(payload.get("severity") or "MEDIUM").upper()
            report.cwe = str(payload.get("cwe") or "N/A")
            report.vulnerable_file = str(payload.get("vulnerable_file") or "")
            report.summary = str(payload.get("summary") or report.summary)
            report.verification_steps = str(payload.get("verification_steps") or "")
        elif diff_text.strip():
            report.title = f"Defensive security patch for {', '.join(report.modified_files[:2])}"
            report.severity = "HIGH"

        if ws.whitecircle_flagged:
            report.whitecircle_checked = True
            report.whitecircle_flagged = True
            report.whitecircle_policies = sorted(set(ws.whitecircle_policies))
            report.diff = ""
        elif gate is not None and diff_text.strip():
            verdict = gate.check_patch(diff_text, analysis_text=report.summary[:1500], session_id=f"{session_id}-final")
            report.whitecircle_checked = verdict.checked
            report.whitecircle_flagged = verdict.flagged
            report.whitecircle_note = verdict.note or verdict.error
            report.whitecircle_policies = list(verdict.flagged_policies)
            if verdict.flagged:
                report.diff = ""

        report.duration_seconds = round(time.monotonic() - started, 2)
        if on_event:
            on_event({"type": "complete", "report": report.to_dict()})
        return report
    finally:
        tmp_ctx.cleanup()
