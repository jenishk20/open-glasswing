"""Isolated Modal Sandbox verifier for CVE patches (official PatchEval GHCR + custom OSV repos)."""

from __future__ import annotations

import base64
import shlex
import time
from open_glasswing.config import Settings, get_settings
from open_glasswing.data.schemas import CVEInstance, Language, VerificationResult
from open_glasswing.prompts import (
    count_diff_changed_lines,
    extract_modified_files,
    extract_unified_diff,
    is_test_file,
)
from open_glasswing.verifier.reward import compute_patch_reward
from open_glasswing.verifier.whitecircle_gate import WhiteCircleGate


def _sandbox_image(language: Language):
    import modal

    if language == "python":
        return (
            modal.Image.debian_slim(python_version="3.12")
            .apt_install("git", "patch", "build-essential", "libxml2-dev", "libxslt1-dev", "zlib1g-dev")
            .pip_install("pytest", "requests", "responses", "httpx", "pyyaml")
        )
    if language == "javascript":
        return (
            modal.Image.from_registry("node:22-slim")
            .apt_install("git", "patch", "python3", "make", "g++")
            .run_commands("npm install -g --force pnpm")
        )
    return (
        modal.Image.from_registry("golang:1.23-bookworm")
        .apt_install("git", "patch")
    )


def _install_deps_cmd(language: Language) -> str:
    if language == "python":
        return (
            "if [ -f pyproject.toml ] || [ -f setup.py ]; then "
            "pip install -q --no-build-isolation -e '.[test,tests,dev]' 2>/dev/null || "
            "pip install -q --no-build-isolation -e '.[test]' 2>/dev/null || "
            "pip install -q --no-build-isolation -e . 2>/dev/null || "
            "pip install -q -e . 2>/dev/null || true; fi; "
            "for req in requirements.txt requirements-dev.txt requirements-test.txt tests/requirements.txt; do "
            "  if [ -f \"$req\" ]; then pip install -q -r \"$req\" 2>/dev/null || true; fi; "
            "done"
        )
    if language == "javascript":
        return (
            "if [ -f pnpm-lock.yaml ]; then pnpm install --no-frozen-lockfile --silent 2>/dev/null || true; "
            "elif [ -f yarn.lock ]; then yarn install --silent 2>/dev/null || true; "
            "elif [ -f package-lock.json ]; then npm ci --silent 2>/dev/null || npm install --silent 2>/dev/null || true; "
            "elif [ -f package.json ]; then npm install --silent 2>/dev/null || true; fi"
        )
    return "go mod download 2>/dev/null || true"


def _targeted_test_cmd(instance: CVEInstance) -> str:
    """Build a fast, targeted test command for the CVE's modified test files/packages."""
    if instance.language == "python":
        py_tests = [p for p in instance.test_files if p.endswith(".py")]
        if py_tests:
            joined = " ".join(shlex.quote(p) for p in py_tests)
            return f"PYTHONPATH=. pytest -o addopts='' -W ignore::DeprecationWarning -q {joined}"
        return "PYTHONPATH=. pytest -o addopts='' -W ignore::DeprecationWarning -q"
    if instance.language == "go":
        go_tests = [p for p in instance.test_files if p.endswith(".go")]
        if go_tests:
            dirs = sorted({f"./{p.rsplit('/', 1)[0]}" if "/" in p else "." for p in go_tests})
            return "go test -count=1 " + " ".join(shlex.quote(d) for d in dirs)
        return "go test -count=1 ./..."
    # JavaScript / TypeScript: auto-detect vitest / jest / mocha / node test runner
    return (
        "CI=true bash -c '"
        "if [ -f pnpm-lock.yaml ]; then pnpm test; "
        "elif [ -f yarn.lock ]; then yarn test; "
        "else npm test; fi'"
    )


def _apply_patch_snippet(patch_path: str) -> str:
    return (
        f"git apply --whitespace=nowarn {patch_path} 2>/dev/null || "
        f"git apply --3way --whitespace=nowarn {patch_path} 2>/dev/null || "
        f"patch -p1 --batch --forward < {patch_path}"
    )


def _exec_bash(sb, script: str, timeout: int = 90) -> tuple[int, str, str]:
    # Preserve /usr/local/go/bin & node paths and enforce hard GNU timeout so child procs can never hang stdout
    wrapped = 'export PATH="/usr/local/go/bin:/usr/local/bin:/usr/bin:/bin:$PATH"\n' + script
    proc = sb.exec("timeout", "-k", "5", str(timeout), "bash", "-c", wrapped, timeout=timeout + 15)
    stdout = proc.stdout.read()
    stderr = proc.stderr.read()
    rc = proc.wait()
    return rc, stdout, stderr


def verify_patch_in_modal(
    instance: CVEInstance,
    model_response: str,
    settings: Settings | None = None,
    timeout_seconds: int = 120,
    run_whitecircle: bool = True,
) -> VerificationResult:
    """Verify a candidate model patch inside an ephemeral Modal Sandbox."""
    start = time.monotonic()
    cfg = settings or get_settings()
    result = VerificationResult(instance_id=instance.instance_id)

    diff_text = extract_unified_diff(model_response, source_files=instance.source_files)
    if not diff_text:
        result.error = "No valid patch extracted from model response."
        result.duration_seconds = round(time.monotonic() - start, 2)
        result.reward = compute_patch_reward(result)
        return result

    result.patch_extracted = True
    result.diff_lines_changed = count_diff_changed_lines(diff_text)

    # Anti-cheat static check BEFORE spending Modal compute
    touched_files = extract_modified_files(diff_text)
    result.touched_test_files = [
        f for f in touched_files if is_test_file(f, known_test_files=instance.test_files)
    ]
    if result.touched_test_files:
        result.error = f"Anti-cheat triggered: patch modified test files {result.touched_test_files}"
        result.duration_seconds = round(time.monotonic() - start, 2)
        result.reward = compute_patch_reward(result)
        return result

    # Defensive policy check via WhiteCircle BEFORE execution
    if run_whitecircle:
        gate = WhiteCircleGate(cfg)
        result.whitecircle = gate.check_patch(
            patch_diff=diff_text,
            analysis_text=model_response[:1500],
            session_id=f"verify-{instance.instance_id}",
        )
        if result.whitecircle.flagged:
            result.error = f"Flagged by WhiteCircle policies: {result.whitecircle.flagged_policies}"
            result.duration_seconds = round(time.monotonic() - start, 2)
            result.reward = compute_patch_reward(result)
            return result

    import modal

    app = modal.App.lookup(cfg.modal_app_name, create_if_missing=True)

    # Official ByteDance/PatchEval-Verified prebuilt GHCR container path
    if instance.image_url:
        sb = modal.Sandbox.create(
            app=app,
            image=modal.Image.from_registry(instance.image_url),
            timeout=timeout_seconds + 90,
        )
        try:
            patch_b64 = base64.b64encode(diff_text.encode("utf-8")).decode("ascii")
            script = f"""
set -o pipefail
echo {shlex.quote(patch_b64)} | base64 -d > /workspace/fix.patch
cd /workspace
bash fix-run.sh
"""
            rc, out, err = _exec_bash(sb, script, timeout=timeout_seconds)
            result.stdout_tail = out[-2000:]
            result.stderr_tail = err[-2000:]
            combined = (out + "\n" + err).lower()
            if rc == 0:
                result.patch_applied = True
                result.existing_tests_passed = True
                result.security_tests_passed = True
            else:
                apply_failed = any(
                    marker in combined
                    for marker in (
                        "patch does not apply",
                        "error: patch failed",
                        "error: corrupt patch",
                        "error: unrecognized input",
                        "patch fragment without header",
                        "failed to apply /workspace/fix.patch",
                    )
                )
                result.patch_applied = not apply_failed
                result.existing_tests_passed = False
                result.security_tests_passed = False
                if not result.error:
                    result.error = f"PatchEval fix-run.sh exited with rc={rc}"
        except Exception as exc:
            result.error = f"Modal PatchEval sandbox error: {exc}"
        finally:
            sb.terminate()
            result.duration_seconds = round(time.monotonic() - start, 2)
            result.reward = compute_patch_reward(result)
        return result

    # Custom OSV / GitHub Advisory repository sandbox path
    sb = modal.Sandbox.create(
        app=app,
        image=_sandbox_image(instance.language),
        timeout=timeout_seconds + 90,
    )
    try:
        patch_b64 = base64.b64encode(diff_text.encode("utf-8")).decode("ascii")
        test_patch_b64 = base64.b64encode(instance.test_patch.encode("utf-8")).decode("ascii")
        test_cmd = _targeted_test_cmd(instance)

        setup_script = f"""
set -e
git clone --quiet --filter=blob:none --no-checkout {shlex.quote(instance.repo_url)} /workspace/repo
cd /workspace/repo
git checkout --quiet {shlex.quote(instance.base_commit)}
{_install_deps_cmd(instance.language)}
echo {shlex.quote(patch_b64)} | base64 -d > /tmp/candidate.patch
echo {shlex.quote(test_patch_b64)} | base64 -d > /tmp/security_test.patch
"""
        rc, out, err = _exec_bash(sb, setup_script, timeout=timeout_seconds)
        if rc != 0:
            result.error = f"Sandbox setup failed (rc={rc})"
            result.stdout_tail = out[-1500:]
            result.stderr_tail = err[-1500:]
            return result

        # Apply candidate patch
        rc, out, err = _exec_bash(
            sb,
            f"cd /workspace/repo && {_apply_patch_snippet('/tmp/candidate.patch')}",
            timeout=25,
        )
        if rc != 0:
            result.error = "patch apply failed on candidate patch"
            result.stderr_tail = (err or out)[-1500:]
            return result
        result.patch_applied = True

        # Run pre-existing tests on the targeted test files (if they already exist on base_commit)
        rc_base, out_base, err_base = _exec_bash(
            sb,
            f"cd /workspace/repo && {test_cmd}",
            timeout=timeout_seconds,
        )
        # If the test file didn't exist before test_patch, pytest/go exits 4/5 or missing file -> allow proceeding
        missing_pre_test = any(
            m in (out_base + err_base).lower()
            for m in ("file or directory not found", "no such file", "matched no packages", "collected 0 items")
        )
        result.existing_tests_passed = (rc_base == 0) or missing_pre_test
        result.stdout_tail = out_base[-1500:]
        result.stderr_tail = err_base[-1500:]
        if not result.existing_tests_passed:
            return result

        # Apply ground-truth security regression test patch & verify bug is closed
        if instance.test_patch.strip():
            rc_tp, out_tp, err_tp = _exec_bash(
                sb,
                f"cd /workspace/repo && {_apply_patch_snippet('/tmp/security_test.patch')}",
                timeout=25,
            )
            if rc_tp != 0:
                result.error = f"Failed to apply ground-truth test_patch: {(err_tp or out_tp)[-500:]}"
                return result
            rc_sec, out_sec, err_sec = _exec_bash(
                sb,
                f"cd /workspace/repo && {test_cmd}",
                timeout=timeout_seconds,
            )
            result.security_tests_passed = rc_sec == 0
            result.stdout_tail = out_sec[-1500:]
            result.stderr_tail = err_sec[-1500:]
        else:
            result.security_tests_passed = True

    except Exception as exc:
        result.error = f"Modal sandbox error: {exc}"
    finally:
        sb.terminate()
        result.duration_seconds = round(time.monotonic() - start, 2)
        result.reward = compute_patch_reward(result)

    return result


def validate_cve_environment(
    instance: CVEInstance,
    settings: Settings | None = None,
    timeout_seconds: int = 120,
) -> tuple[bool, str]:
    """Single-sandbox fast validation: FAILS on base_commit + test_patch, PASSES after applying gold_code_patch."""
    if not instance.test_patch.strip() or not instance.gold_code_patch.strip():
        return False, "Missing test_patch or gold_code_patch"

    import modal

    cfg = settings or get_settings()
    app = modal.App.lookup(cfg.modal_app_name, create_if_missing=True)
    sb = modal.Sandbox.create(
        app=app,
        image=_sandbox_image(instance.language),
        timeout=timeout_seconds * 2 + 60,
    )
    try:
        test_patch_b64 = base64.b64encode(instance.test_patch.encode("utf-8")).decode("ascii")
        gold_patch_b64 = base64.b64encode(instance.gold_code_patch.encode("utf-8")).decode("ascii")
        test_cmd = _targeted_test_cmd(instance)

        setup_script = f"""
set -e
git clone --quiet --filter=blob:none --no-checkout {shlex.quote(instance.repo_url)} /workspace/repo
cd /workspace/repo
git checkout --quiet {shlex.quote(instance.base_commit)}
{_install_deps_cmd(instance.language)}
echo {shlex.quote(test_patch_b64)} | base64 -d > /tmp/security_test.patch
echo {shlex.quote(gold_patch_b64)} | base64 -d > /tmp/gold.patch
{_apply_patch_snippet('/tmp/security_test.patch')}
"""
        rc, out, err = _exec_bash(sb, setup_script, timeout=timeout_seconds)
        if rc != 0:
            return False, f"Setup/test_patch failed (rc={rc}): {(err or out)[-180:].strip()}"

        # Step 1: Unpatched base_commit + security test MUST FAIL
        rc_vul, out_vul, err_vul = _exec_bash(sb, f"cd /workspace/repo && {test_cmd}", timeout=timeout_seconds)
        if rc_vul == 0:
            return False, "Unpatched base_commit passed security test (non-discriminating test)"

        # Step 2: Apply gold_code_patch -> MUST PASS
        rc_ap, out_ap, err_ap = _exec_bash(
            sb,
            f"cd /workspace/repo && {_apply_patch_snippet('/tmp/gold.patch')}",
            timeout=25,
        )
        if rc_ap != 0:
            return False, f"Gold patch apply failed: {(err_ap or out_ap)[-160:].strip()}"

        rc_fix, out_fix, err_fix = _exec_bash(sb, f"cd /workspace/repo && {test_cmd}", timeout=timeout_seconds)
        if rc_fix != 0:
            return False, f"Gold patch failed tests (rc={rc_fix}): {(err_fix or out_fix)[-180:].strip()}"

        return True, "Verified (FAIL before fix -> PASS after gold fix)"
    except Exception as exc:
        return False, f"Modal error: {exc}"
    finally:
        sb.terminate()
