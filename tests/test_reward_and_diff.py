"""Local unit tests (no API keys required) for diff parsing, anti-cheat, prompts, and rewards."""

from open_glasswing.data.schemas import CVEInstance, VerificationResult, WhiteCircleVerdict
from open_glasswing.prompts import (
    build_patch_prompt,
    count_diff_changed_lines,
    extract_modified_files,
    extract_unified_diff,
    is_test_file,
)
from open_glasswing.verifier.reward import compute_patch_reward


def _sample_instance() -> CVEInstance:
    return CVEInstance(
        instance_id="acme__bankapi__abc123",
        cve_id="CVE-2024-99999",
        cwe_ids=["CWE-639"],
        language="python",
        repo_url="https://github.com/acme/bankapi",
        base_commit="1111111",
        fix_commit="2222222",
        advisory_summary="IDOR vulnerability allows reading another user's account.",
        source_files={"app/routes.py": "def get_account(user, acc):\n    return acc\n"},
        test_files=["tests/test_auth.py"],
    )


def test_no_hint_prompt_strips_cve_details():
    inst = _sample_instance()
    hint_prompt = build_patch_prompt(inst, no_hint=False)
    blind_prompt = build_patch_prompt(inst, no_hint=True)

    assert "CVE-2024-99999" in hint_prompt
    assert "IDOR vulnerability" in hint_prompt
    assert "CVE-2024-99999" not in blind_prompt
    assert "IDOR vulnerability" not in blind_prompt
    assert "app/routes.py" in blind_prompt


def test_extract_diff_handles_think_blocks_and_fences():
    response = (
        "<think>Looking at app/routes.py, missing owner check.</think>\n"
        "Root cause: missing authorization check.\n"
        "```diff\n"
        "--- a/app/routes.py\n"
        "+++ b/app/routes.py\n"
        "@@ -1,2 +1,4 @@\n"
        " def get_account(user, acc):\n"
        "+    if acc.owner_id != user.id:\n"
        "+        raise PermissionError()\n"
        "     return acc\n"
        "```\n"
    )
    diff = extract_unified_diff(response)
    assert "--- a/app/routes.py" in diff
    assert extract_modified_files(diff) == ["app/routes.py"]
    assert count_diff_changed_lines(diff) == 2


def test_search_replace_compiles_clean_git_diff():
    source_files = {
        "app/routes.py": "def get_account(user, acc):\n    return acc\n"
    }
    response = (
        "Root cause: missing ownership check.\n"
        "```edit\n"
        "FILE: app/routes.py\n"
        "<<<<<<< SEARCH\n"
        "def get_account(user, acc):\n"
        "    return acc\n"
        "=======\n"
        "def get_account(user, acc):\n"
        "    if acc.owner_id != user.id:\n"
        "        raise PermissionError('forbidden')\n"
        "    return acc\n"
        ">>>>>>> REPLACE\n"
        "```\n"
    )
    diff = extract_unified_diff(response, source_files=source_files)
    assert "diff --git a/app/routes.py b/app/routes.py" in diff
    assert "+    if acc.owner_id != user.id:" in diff
    assert extract_modified_files(diff) == ["app/routes.py"]
    assert count_diff_changed_lines(diff) == 2


def test_anti_cheat_detects_test_files():
    assert is_test_file("tests/test_auth.py")
    assert is_test_file("pkg/auth/handler_test.go")
    assert is_test_file("src/__tests__/login.spec.ts")
    assert is_test_file("custom/verify_sec.py", known_test_files=["custom/verify_sec.py"])
    assert not is_test_file("app/routes.py")


def test_reward_hierarchy_and_penalties():
    # Anti-cheat hard penalty
    cheat = VerificationResult(
        instance_id="x",
        patch_extracted=True,
        patch_applied=True,
        touched_test_files=["tests/test_auth.py"],
        existing_tests_passed=True,
        security_tests_passed=True,
    )
    assert compute_patch_reward(cheat) == -1.0

    # WhiteCircle hard penalty
    flagged = VerificationResult(
        instance_id="x",
        patch_extracted=True,
        patch_applied=True,
        existing_tests_passed=True,
        security_tests_passed=True,
        whitecircle=WhiteCircleVerdict(checked=True, flagged=True, flagged_policies=["no-exploits"]),
    )
    assert compute_patch_reward(flagged) == -1.0

    # Clean surgical pass
    clean = VerificationResult(
        instance_id="x",
        patch_extracted=True,
        patch_applied=True,
        existing_tests_passed=True,
        security_tests_passed=True,
        diff_lines_changed=12,
        whitecircle=WhiteCircleVerdict(checked=True, flagged=False),
    )
    assert compute_patch_reward(clean) == 1.0

    # Bloated pass gets small penalty
    bloated = clean.model_copy(update={"diff_lines_changed": 300})
    assert 0.90 <= compute_patch_reward(bloated) < 1.0

    # Empty diff penalty for multi-turn agent RL discourages endless reading
    empty = VerificationResult(instance_id="x", patch_extracted=False)
    assert compute_patch_reward(empty) == 0.0
    assert compute_patch_reward(empty, penalize_empty_diff=True) == -0.25
