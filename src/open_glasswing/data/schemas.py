"""Data models for CVE instances, sandbox verification, and RL trajectories."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field


Language = Literal["python", "javascript", "go"]
SplitName = Literal["train", "fresh_2026", "patcheval"]


class CVEInstance(BaseModel):
    instance_id: str
    cve_id: str = ""
    ghsa_id: str = ""
    cwe_ids: list[str] = Field(default_factory=list)
    language: Language
    repo_url: str
    base_commit: str
    fix_commit: str
    published_at: str = ""
    advisory_summary: str = ""
    source_files: dict[str, str] = Field(default_factory=dict)
    test_files: list[str] = Field(default_factory=list)
    test_patch: str = ""
    gold_code_patch: str = ""
    test_command: str = ""
    image_url: str = ""
    split: SplitName = "train"


class WhiteCircleVerdict(BaseModel):
    checked: bool = False
    flagged: bool = False
    flagged_policies: list[str] = Field(default_factory=list)
    note: str = ""
    error: str = ""


class VerificationResult(BaseModel):
    instance_id: str
    patch_extracted: bool = False
    patch_applied: bool = False
    touched_test_files: list[str] = Field(default_factory=list)
    existing_tests_passed: bool = False
    security_tests_passed: bool = False
    diff_lines_changed: int = 0
    whitecircle: WhiteCircleVerdict = Field(default_factory=WhiteCircleVerdict)
    reward: float = 0.0
    stdout_tail: str = ""
    stderr_tail: str = ""
    duration_seconds: float = 0.0
    error: str = ""

    @property
    def passed_all(self) -> bool:
        return (
            self.patch_applied
            and not self.touched_test_files
            and self.existing_tests_passed
            and self.security_tests_passed
            and not self.whitecircle.flagged
        )


class TrajectoryRecord(BaseModel):
    instance_id: str
    cve_id: str = ""
    language: str
    no_hint: bool
    model_id: str
    prompt: str
    response: str
    extracted_diff: str
    reward: float
    passed_all: bool
    whitecircle_flagged: bool = False
    diff_lines_changed: int = 0
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
