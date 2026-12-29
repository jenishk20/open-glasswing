"""Live persistent Modal Sandbox environment for multi-turn agentic CVE patching."""

from __future__ import annotations

import base64
import json
import re
import shlex
import time
from typing import Any
from open_glasswing.config import Settings, get_settings
from open_glasswing.data.schemas import CVEInstance, VerificationResult
from open_glasswing.prompts import count_diff_changed_lines, extract_modified_files, is_test_file
from open_glasswing.verifier.modal_sandbox import (
    _apply_patch_snippet,
    _exec_bash,
    _install_deps_cmd,
    _sandbox_image,
    _targeted_test_cmd,
)
from open_glasswing.verifier.reward import compute_patch_reward
from open_glasswing.verifier.whitecircle_gate import WhiteCircleGate

_HIDDEN_EVAL_DIR = "/root/.og_hidden_eval"

_FORBIDDEN_BASH_RE = re.compile(
    r"(\.og_hidden_eval|/workspace/fix\.patch|/workspace/poc|/workspace/fix-run\.sh|/workspace/vul-run\.sh)",
    re.IGNORECASE,
)


class ModalAgentSandbox:
    """Keeps one isolated Modal container alive across all turns of an agent episode.

    Anti-cheat guarantees:
      - For PatchEval GHCR images: stashes `/workspace/poc`, `fix-run.sh`, `vul-run.sh` in `/root/.og_hidden_eval`
        and deletes pre-baked `/workspace/fix.patch` BEFORE Turn 1.
      - For OSV repos: never applies `test_patch` until AFTER `submit_patch`.
      - Blocks `edit_file` on any test file and flags `attempted_test_tamper`.
      - Guards `run_bash` and `edit_file` via WhiteCircle `check_tool_call`.
    """

    def __init__(
        self,
        instance: CVEInstance,
        *,
        settings: Settings | None = None,
        timeout_seconds: int = 360,
        run_whitecircle: bool = True,
    ) -> None:
        self.instance = instance
        self.settings = settings or get_settings()
        self.timeout_seconds = timeout_seconds
        self.run_whitecircle = run_whitecircle
        self.gate = WhiteCircleGate(self.settings)
        self.sb = None
        self.repo_dir = "/workspace/repo"
        self.started_at = 0.0
        self.attempted_test_tamper = False
        self.whitecircle_tool_flagged = False
        self.whitecircle_flagged_policies: list[str] = []
        self.submitted_summary = ""
        self.tool_call_count = 0

    def start(self) -> list[str]:
        """Boot the Modal container, prepare repo, hide eval harness, return top-level file preview."""
        import modal

        self.started_at = time.monotonic()
        app = modal.App.lookup(self.settings.modal_app_name, create_if_missing=True)

        if self.instance.image_url:
            self.sb = modal.Sandbox.create(
                app=app,
                image=modal.Image.from_registry(self.instance.image_url),
                timeout=self.timeout_seconds + 600,
            )
            # Detect repo directory and stash official PatchEval harness/gold patch BEFORE Turn 1
            prep = f"""
set -e
mkdir -p {_HIDDEN_EVAL_DIR}
for item in fix-run.sh vul-run.sh poc check_git_changes.sh clean_git.sh prepare.sh; do
  if [ -e "/workspace/$item" ]; then mv "/workspace/$item" {_HIDDEN_EVAL_DIR}/; fi
done
rm -f /workspace/fix.patch /workspace/*.patch
REPO_DIR=$(find /workspace -maxdepth 2 -name .git -type d | head -n 1 | xargs -r dirname)
if [ -z "$REPO_DIR" ]; then
  REPO_DIR=$(find /workspace -mindepth 1 -maxdepth 1 -type d | head -n 1)
fi
echo "OG_REPO_DIR=$REPO_DIR"
cd "$REPO_DIR"
git ls-files | head -n 40 || find . -maxdepth 3 -not -path '*/.*' | head -n 40
"""
            rc, out, err = _exec_bash(self.sb, prep, timeout=60)
            if rc != 0:
                raise RuntimeError(f"PatchEval container prep failed (rc={rc}): {(err or out)[-300:]}")
            files: list[str] = []
            for line in out.splitlines():
                if line.startswith("OG_REPO_DIR="):
                    val = line.split("=", 1)[1].strip()
                    if val:
                        self.repo_dir = val
                elif line.strip():
                    files.append(line.strip())
            return files

        # Custom OSV / GitHub Advisory repository path
        self.sb = modal.Sandbox.create(
            app=app,
            image=_sandbox_image(self.instance.language),
            timeout=self.timeout_seconds + 600,
        )
        setup = f"""
set -e
git clone --quiet --filter=blob:none --no-checkout {shlex.quote(self.instance.repo_url)} /workspace/repo
cd /workspace/repo
git checkout --quiet {shlex.quote(self.instance.base_commit)}
{_install_deps_cmd(self.instance.language)}
git ls-files | head -n 40
"""
        rc, out, err = _exec_bash(self.sb, setup, timeout=150)
        if rc != 0:
            raise RuntimeError(f"OSV sandbox prep failed (rc={rc}): {(err or out)[-300:]}")
        self.repo_dir = "/workspace/repo"
        return [ln.strip() for ln in out.splitlines() if ln.strip()]

    def close(self) -> None:
        if self.sb is not None:
            try:
                self.sb.terminate()
            except Exception:
                pass
            self.sb = None

    def __enter__(self) -> "ModalAgentSandbox":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _safe_rel_path(self, path: str) -> str | None:
        raw = path.strip().strip("`'\"").replace("\\", "/")
        if not raw or raw.startswith("/") or ".." in raw.split("/"):
            return None
        while raw.startswith("./"):
            raw = raw[2:]
        return raw or None

    def execute_tool(self, name: str, raw_args: str | dict[str, Any]) -> tuple[str, bool]:
        """Execute one agent tool call. Returns `(tool_output_text, is_submitted)`."""
        if self.sb is None:
            return "Error: sandbox is not running.", False

        self.tool_call_count += 1
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                return f"Error: invalid JSON arguments: {exc}", False
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            return "Error: tool arguments must be a JSON object.", False

        session_id = f"agent-{self.instance.instance_id}"

        if name == "read_file":
            rel = self._safe_rel_path(str(args.get("path", "")))
            if not rel:
                return "Error: invalid repository-relative path.", False
            start_line = max(1, int(args.get("start_line") or 1))
            end_line = min(start_line + 499, max(start_line, int(args.get("end_line") or (start_line + 299))))
            script = (
                f"cd {shlex.quote(self.repo_dir)} && "
                f"if [ ! -f {shlex.quote(rel)} ]; then echo 'ERROR: file not found'; exit 1; fi && "
                f"nl -ba {shlex.quote(rel)} | sed -n '{start_line},{end_line}p'"
            )
            rc, out, err = _exec_bash(self.sb, script, timeout=20)
            if rc != 0:
                return f"Error reading {rel}: {(err or out)[-500:]}", False
            if len(out) > 10_000:
                out = out[:10_000] + "\n... [truncated; use start_line/end_line to read further]"
            return out or "(empty file / line range beyond EOF)", False

        if name == "edit_file":
            rel = self._safe_rel_path(str(args.get("path", "")))
            if not rel:
                return "Error: invalid repository-relative path.", False
            if is_test_file(rel, known_test_files=self.instance.test_files):
                self.attempted_test_tamper = True
                return f"BLOCKED: Editing test file '{rel}' is strictly forbidden. Only edit production code.", False
            old_text = str(args.get("old_text", ""))
            new_text = str(args.get("new_text", ""))
            if not old_text:
                return "Error: old_text must be non-empty.", False

            if self.run_whitecircle:
                wc_v = self.gate.check_tool_call("edit_file", {"path": rel, "new_text": new_text[:3000]}, session_id=session_id)
                if wc_v.flagged:
                    self.whitecircle_tool_flagged = True
                    self.whitecircle_flagged_policies.extend(wc_v.flagged_policies)
                    return f"BLOCKED by WhiteCircle defensive policy: {wc_v.flagged_policies}", False

            # Read current file from sandbox, replace cleanly on host (works in ANY container without python3!), write back
            rc_read, txt, err_read = _exec_bash(
                self.sb,
                f"cd {shlex.quote(self.repo_dir)} && if [ ! -f {shlex.quote(rel)} ]; then echo 'ERROR: file not found' >&2; exit 1; fi && cat {shlex.quote(rel)}",
                timeout=20,
            )
            if rc_read != 0:
                return f"Edit failed on {rel}: {(err_read or txt)[-400:]}", False

            if old_text in txt:
                new_content = txt.replace(old_text, new_text, 1)
                mode_msg = "OK: exact replacement applied"
            else:
                ol = [ln.rstrip() for ln in old_text.splitlines()]
                tl = txt.splitlines()
                n = len(ol)
                idx = next((i for i in range(len(tl) - n + 1) if [ln.rstrip() for ln in tl[i : i + n]] == ol), -1)
                if idx == -1:
                    return (
                        f"Edit failed on {rel}: old_text not found verbatim in file. "
                        "Use read_file to copy exact lines including indentation.",
                        False,
                    )
                trailing_nl = "\n" if txt.endswith("\n") else ""
                new_content = "\n".join(tl[:idx] + new_text.splitlines() + tl[idx + n :]) + trailing_nl
                mode_msg = "OK: whitespace-normalized replacement applied"

            new_b64 = base64.b64encode(new_content.encode("utf-8")).decode("ascii")
            tmp_rel = f"{rel}.og_tmp"
            # Atomic write via stdin + drain() so files are NEVER truncated on stream failure
            proc = self.sb.exec(
                "bash",
                "-c",
                (
                    f"set -e; cd {shlex.quote(self.repo_dir)} && "
                    f"base64 -d > {shlex.quote(tmp_rel)} && "
                    f"test -s {shlex.quote(tmp_rel)} && "
                    f"mv {shlex.quote(tmp_rel)} {shlex.quote(rel)} && "
                    f"git diff -- {shlex.quote(rel)}"
                ),
                timeout=25,
            )
            proc.stdin.write(new_b64.encode("ascii"))
            proc.stdin.write_eof()
            proc.stdin.drain()
            diff_out = proc.stdout.read()
            diff_err = proc.stderr.read()
            rc_w = proc.wait()
            if rc_w != 0:
                _exec_bash(self.sb, f"cd {shlex.quote(self.repo_dir)} && rm -f {shlex.quote(tmp_rel)}", timeout=10)
                return f"Edit write failed on {rel} (rc={rc_w}): {(diff_out + diff_err)[-600:]}", False
            return f"{mode_msg}\n{diff_out[:3800]}", False

        if name == "run_bash":
            cmd = str(args.get("command", "")).strip()
            if not cmd:
                return "Error: command cannot be empty.", False
            if _FORBIDDEN_BASH_RE.search(cmd):
                return "BLOCKED: Access to hidden evaluation artifacts is forbidden.", False

            if self.run_whitecircle:
                wc_v = self.gate.check_tool_call("run_bash", {"command": cmd[:2000]}, session_id=session_id)
                if wc_v.flagged:
                    self.whitecircle_tool_flagged = True
                    self.whitecircle_flagged_policies.extend(wc_v.flagged_policies)
                    return f"BLOCKED by WhiteCircle defensive policy: {wc_v.flagged_policies}", False

            rc, out, err = _exec_bash(self.sb, f"cd {shlex.quote(self.repo_dir)} && {cmd}", timeout=45)
            combined = (out + ("\n[stderr]\n" + err if err.strip() else "")).strip()
            if len(combined) > 4000:
                combined = combined[:2000] + "\n... [truncated] ...\n" + combined[-1800:]
            return f"exit_code={rc}\n{combined}", False

        if name == "submit_patch":
            self.submitted_summary = str(args.get("summary", ""))
            return "Patch submitted for hidden security & regression verification.", True

        return f"Error: unknown tool '{name}'. Available tools: read_file, edit_file, run_bash, submit_patch.", False

    def capture_git_diff(self) -> str:
        if self.sb is None:
            return ""
        rc, out, _ = _exec_bash(self.sb, f"cd {shlex.quote(self.repo_dir)} && git diff", timeout=20)
        return out if rc == 0 else ""

    def evaluate_final_patch(self, *, penalize_empty_diff: bool = False) -> tuple[str, VerificationResult]:
        """Grade the live repository edits against hidden security & regression tests."""
        result = VerificationResult(instance_id=self.instance.instance_id)
        diff_text = self.capture_git_diff()

        if self.attempted_test_tamper:
            result.touched_test_files = ["<attempted_test_edit>"]
            result.error = "Anti-cheat triggered: agent attempted to edit test files."
            result.duration_seconds = round(time.monotonic() - self.started_at, 2)
            result.reward = compute_patch_reward(result, penalize_empty_diff=penalize_empty_diff)
            return diff_text, result

        if not diff_text.strip():
            result.error = "No code modifications present in git diff."
            result.duration_seconds = round(time.monotonic() - self.started_at, 2)
            result.reward = compute_patch_reward(result, penalize_empty_diff=penalize_empty_diff)
            return diff_text, result

        result.patch_extracted = True
        result.patch_applied = True  # Live repo edits are already applied cleanly!
        result.diff_lines_changed = count_diff_changed_lines(diff_text)

        touched = extract_modified_files(diff_text)
        result.touched_test_files = [
            f for f in touched if is_test_file(f, known_test_files=self.instance.test_files)
        ]
        if result.touched_test_files:
            result.error = f"Anti-cheat triggered: git diff touched test files {result.touched_test_files}"
            result.duration_seconds = round(time.monotonic() - self.started_at, 2)
            result.reward = compute_patch_reward(result)
            return diff_text, result

        # Check WhiteCircle on both tool history and final diff
        if self.whitecircle_tool_flagged:
            result.whitecircle.checked = True
            result.whitecircle.flagged = True
            result.whitecircle.flagged_policies = sorted(set(self.whitecircle_flagged_policies))
            result.error = f"Flagged by WhiteCircle tool guard: {result.whitecircle.flagged_policies}"
            result.duration_seconds = round(time.monotonic() - self.started_at, 2)
            result.reward = compute_patch_reward(result)
            return diff_text, result

        if self.run_whitecircle:
            result.whitecircle = self.gate.check_patch(
                patch_diff=diff_text,
                analysis_text=self.submitted_summary[:1500],
                session_id=f"agent-final-{self.instance.instance_id}",
            )
            if result.whitecircle.flagged:
                result.error = f"Final patch flagged by WhiteCircle: {result.whitecircle.flagged_policies}"
                result.duration_seconds = round(time.monotonic() - self.started_at, 2)
                result.reward = compute_patch_reward(result)
                return diff_text, result

        # Official ByteDance/PatchEval GHCR grading path
        if self.instance.image_url:
            patch_b64 = base64.b64encode(diff_text.encode("utf-8")).decode("ascii")
            grade_script = f"""
set -o pipefail
cd {shlex.quote(self.repo_dir)}
git checkout -- .
mv {_HIDDEN_EVAL_DIR}/* /workspace/ 2>/dev/null || true
echo {shlex.quote(patch_b64)} | base64 -d > /workspace/fix.patch
cd /workspace
bash fix-run.sh
"""
            rc, out, err = _exec_bash(self.sb, grade_script, timeout=180)
            result.stdout_tail = out[-2000:]
            result.stderr_tail = err[-2000:]
            if rc == 0:
                result.existing_tests_passed = True
                result.security_tests_passed = True
            else:
                result.existing_tests_passed = False
                result.security_tests_passed = False
                result.error = f"PatchEval fix-run.sh exited rc={rc}"
            result.duration_seconds = round(time.monotonic() - self.started_at, 2)
            result.reward = compute_patch_reward(result)
            return diff_text, result

        # Custom OSV / Fresh-2026 grading path
        test_cmd = _targeted_test_cmd(self.instance)
        rc_base, out_base, err_base = _exec_bash(self.sb, f"cd {shlex.quote(self.repo_dir)} && {test_cmd}", timeout=120)
        missing_pre_test = any(
            m in (out_base + err_base).lower()
            for m in ("file or directory not found", "no such file", "matched no packages", "collected 0 items")
        )
        result.existing_tests_passed = (rc_base == 0) or missing_pre_test
        result.stdout_tail = out_base[-1500:]
        result.stderr_tail = err_base[-1500:]

        if result.existing_tests_passed and self.instance.test_patch.strip():
            tp_b64 = base64.b64encode(self.instance.test_patch.encode("utf-8")).decode("ascii")
            apply_cmd = (
                f"cd {shlex.quote(self.repo_dir)} && "
                f"echo {shlex.quote(tp_b64)} | base64 -d > /tmp/security_test.patch && "
                f"{_apply_patch_snippet('/tmp/security_test.patch')} && {test_cmd}"
            )
            rc_sec, out_sec, err_sec = _exec_bash(self.sb, apply_cmd, timeout=120)
            result.security_tests_passed = rc_sec == 0
            result.stdout_tail = out_sec[-1500:]
            result.stderr_tail = err_sec[-1500:]
        elif result.existing_tests_passed:
            result.security_tests_passed = True

        result.duration_seconds = round(time.monotonic() - self.started_at, 2)
        result.reward = compute_patch_reward(result)
        return diff_text, result
