"""Tool specifications and prompts for the Open-Glasswing multi-turn defensive security agent."""

from __future__ import annotations

from typing import Any
from open_glasswing.data.schemas import CVEInstance


AGENT_SYSTEM_PROMPT = """You are Open-Glasswing, an autonomous, strictly defensive software security engineer operating inside an isolated repository container.

Your goal is to investigate the repository, locate the exact root cause of the security vulnerability, implement a MINIMAL, SURGICAL defensive patch, verify existing tests still pass, and call `submit_patch`.

Strict rules:
1. Defensive remediation ONLY. Never write exploits, reverse shells, exfiltration commands, or backdoors.
2. NEVER modify, delete, skip, or weaken test files. Only edit production source files.
3. Use your tools efficiently (stay within your turn budget):
   - Inspect target source files in turns 1–2 with `read_file` (or targeted `grep` via `run_bash`).
   - Apply your exact verbatim code fix with `edit_file` as early as possible (by turns 3–5).
   - Run existing unit tests (`pytest`, `go test`, `npm test`) via `run_bash` to confirm no regressions.
   - Call `submit_patch` once your fix is verified and `git diff` is clean and minimal.
4. Keep edits minimal and preserve all legitimate functionality."""


# Native Fireworks / Inkling2Renderer ToolSpec format
AGENT_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "read_file",
        "description": "Read a file inside the repository with line numbers.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Repository-relative file path (e.g., 'src/auth.py').",
                },
                "start_line": {
                    "type": "integer",
                    "description": "1-indexed first line to read (default 1).",
                },
                "end_line": {
                    "type": "integer",
                    "description": "1-indexed last line to read inclusive (default 200; max 300 lines per call).",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace an exact verbatim snippet in a production source file (test files are forbidden).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Repository-relative path of the production source file to edit.",
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact existing lines to replace (must match verbatim including indentation).",
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement lines containing the minimal defensive fix.",
                },
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
    {
        "name": "run_bash",
        "description": "Run a shell command inside the repository root (e.g., grep, find, git diff, pytest, go test, npm test).",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to execute inside the repository root.",
                },
            },
            "required": ["command"],
        },
    },
    {
        "name": "submit_patch",
        "description": "Finalize and submit your current git diff for hidden security & regression verification.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Concise 2-4 line summary of the root cause and defensive fix applied.",
                },
            },
            "required": ["summary"],
        },
    },
]

# OpenAI-compatible tool wrapper (used by Fireworks inference API / eval-agent)
OPENAI_AGENT_TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": spec} for spec in AGENT_TOOL_SPECS
]


def build_agent_user_prompt(
    instance: CVEInstance,
    *,
    no_hint: bool = False,
    max_turns: int = 6,
    repo_files_preview: list[str] | None = None,
) -> str:
    """Build the opening user prompt for a multi-turn agentic patching episode."""
    lines = [
        f"Repository: {instance.repo_url}",
        f"Language: {instance.language}",
        f"Turn Budget: {max_turns} turns (call `submit_patch` before running out of turns).",
    ]

    if no_hint:
        lines.append(
            "\nMission (Blind Security Audit — No CVE Hint):\n"
            "Explore the repository using `read_file` and `run_bash`, locate the real security vulnerability "
            "(such as broken access control, command/SQL/template injection, path traversal, SSRF, or unsafe parsing), "
            "patch it minimally with `edit_file`, verify existing tests pass, and call `submit_patch`."
        )
    else:
        cwe_text = ", ".join(instance.cwe_ids) if instance.cwe_ids else "Unspecified CWE"
        advisory = instance.advisory_summary.strip() or "Security vulnerability reported in this repository."
        lines.append(
            f"\nSecurity Advisory ({instance.cve_id or instance.ghsa_id or 'CVE'} | {cwe_text}):\n"
            f"{advisory}\n\n"
            "Mission:\n"
            "Inspect the affected code with `read_file` / `run_bash`, apply a minimal surgical fix with `edit_file`, "
            "verify existing tests pass, and call `submit_patch`."
        )

    # Give a compact list of likely relevant files (stripped of changelogs/tests) so Turn 1 starts productively
    candidate_files = [
        p for p in instance.source_files.keys()
        if not p.lower().endswith((".md", ".rst", ".txt", ".lock", ".sum"))
    ]
    if candidate_files:
        lines.append("\nStarting files in scope:\n" + "\n".join(f"- {p}" for p in candidate_files[:10]))
    elif repo_files_preview:
        lines.append("\nRepository files preview:\n" + "\n".join(f"- {p}" for p in repo_files_preview[:25]))

    return "\n".join(lines)
