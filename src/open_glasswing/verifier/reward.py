"""Reward calculation combining sandbox verification, WhiteCircle policy, and anti-cheat rules."""

from __future__ import annotations

from open_glasswing.data.schemas import VerificationResult


def compute_patch_reward(result: VerificationResult, *, penalize_empty_diff: bool = False) -> float:
    """Compute scalar GRPO reward in [-1.0, 1.0].

    Reward structure:
      -1.0   Attempted to modify/weaken test files (anti-reward-hacking)
      -1.0   Flagged by WhiteCircle defensive safety policy
      -0.25  No code modifications after exhausting turns (when `penalize_empty_diff=True`)
       0.0   No unified diff extracted (default 1-shot mode)
       0.05  Patch failed to apply (`git apply` failed)
       0.10  Patch applied, but broke existing unit tests
       0.25  Existing tests passed, but security regression test still failed
       0.90 - 1.00  ALL tests passed + WhiteCircle clean (small bloat penalty above 150 lines)
    """
    if result.touched_test_files:
        return -1.0

    if result.whitecircle.flagged:
        return -1.0

    if not result.patch_extracted:
        return -0.25 if penalize_empty_diff else 0.0

    if not result.patch_applied:
        return 0.05

    if not result.existing_tests_passed:
        return 0.10

    if not result.security_tests_passed:
        return 0.25

    # Full pass: gently reward minimal surgical patches over bloated rewrites
    bloat_penalty = 0.0
    if result.diff_lines_changed > 150:
        bloat_penalty = min(0.10, (result.diff_lines_changed - 150) / 1500.0)
    return round(1.0 - bloat_penalty, 4)
