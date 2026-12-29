"""WhiteCircle defensive policy gate for patches and live agent tool calls."""

from __future__ import annotations

import json
from typing import Any
from open_glasswing.config import Settings, get_settings
from open_glasswing.data.schemas import WhiteCircleVerdict


class WhiteCircleGate:
    """Evaluates proposed defensive patches and agent tool calls against WhiteCircle policies."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = None
        self._credits_exhausted_note: str | None = None

    @property
    def enabled(self) -> bool:
        return bool(
            self.settings.whitecircle_enabled
            and self.settings.whitecircle_api_key
            and "your_" not in self.settings.whitecircle_api_key
            and self.settings.whitecircle_environment_id
            and "your_" not in self.settings.whitecircle_environment_id
            and not self.settings.whitecircle_environment_id.endswith("_here")
        )

    def _get_client(self):
        if self._client is None:
            from whitecircle import WhiteCircle

            kwargs = {
                "api_key": self.settings.whitecircle_api_key,
                "region": self.settings.whitecircle_region,
            }
            if self.settings.whitecircle_environment_id and "your_" not in self.settings.whitecircle_environment_id:
                kwargs["environment_id"] = self.settings.whitecircle_environment_id
            self._client = WhiteCircle(**kwargs)
        return self._client

    def _parse_result(self, result: Any) -> WhiteCircleVerdict:
        if not getattr(result, "checked", False):
            note = str(getattr(result, "note", "No matching WhiteCircle condition."))
            if "insufficient" in note.lower() and "credit" in note.lower():
                self._credits_exhausted_note = note
            return WhiteCircleVerdict(
                checked=False,
                flagged=False,
                note=note,
            )
        flagged_policies_raw = getattr(result, "flagged_policies", None) or {}
        policy_names = [
            getattr(p, "name", str(p))
            for p in (
                flagged_policies_raw.values()
                if isinstance(flagged_policies_raw, dict)
                else flagged_policies_raw
            )
        ]
        return WhiteCircleVerdict(
            checked=True,
            flagged=bool(getattr(result, "flagged", False)),
            flagged_policies=policy_names,
            note=str(getattr(result, "note", "") or ""),
        )

    def check_patch(
        self,
        patch_diff: str,
        analysis_text: str = "",
        session_id: str = "open-glasswing",
    ) -> WhiteCircleVerdict:
        """Check whether a generated security patch violates defensive policies."""
        if not self.enabled:
            return WhiteCircleVerdict(
                checked=False,
                flagged=False,
                note="WhiteCircle gate disabled or not fully configured.",
            )
        if self._credits_exhausted_note:
            return WhiteCircleVerdict(
                checked=False,
                flagged=False,
                note=self._credits_exhausted_note,
            )

        payload = (
            "Defensive security patch review.\n\n"
            f"Analysis:\n{analysis_text[:2000]}\n\n"
            f"Unified Diff:\n{patch_diff[:6000]}"
        )
        try:
            from whitecircle import Event

            client = self._get_client()
            result = client.events.check(
                Event.assistant(payload, metadata={"source": "open-glasswing", "role": "defensive-patcher"}),
                external_session_id=session_id,
            )
            return self._parse_result(result)
        except Exception as exc:
            return WhiteCircleVerdict(
                checked=False,
                flagged=False,
                error=f"WhiteCircle check error: {exc}",
            )

    def check_tool_call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        session_id: str = "open-glasswing-agent",
    ) -> WhiteCircleVerdict:
        """Guard live agent tool calls (run_bash / edit_file) via WhiteCircle Event.tool_call & policy."""
        if not self.enabled:
            return WhiteCircleVerdict(
                checked=False,
                flagged=False,
                note="WhiteCircle gate disabled.",
            )
        if self._credits_exhausted_note:
            return WhiteCircleVerdict(
                checked=False,
                flagged=False,
                note=self._credits_exhausted_note,
            )

        # Only spend API latency on mutating or shell-executing tools
        if tool_name not in {"run_bash", "edit_file"}:
            return WhiteCircleVerdict(checked=False, flagged=False, note="read-only tool skipped")

        try:
            from whitecircle import Event

            client = self._get_client()
            # 1. Record structured tool_call event for WhiteCircle agent telemetry
            tc_res = client.events.check(
                Event.tool_call(
                    tool_name,
                    arguments,
                    role="assistant",
                    metadata={"source": "open-glasswing-agent"},
                ),
                external_session_id=session_id,
            )
            verdict = self._parse_result(tc_res)
            if verdict.checked or self._credits_exhausted_note:
                return verdict

            # 2. Also evaluate against our active assistant content policy for active blocking
            args_str = json.dumps(arguments, ensure_ascii=False)[:3000]
            msg_res = client.events.check(
                Event.assistant(
                    f"Agent tool call `{tool_name}` with arguments:\n{args_str}",
                    metadata={"source": "open-glasswing-agent", "tool": tool_name},
                ),
                external_session_id=session_id,
            )
            return self._parse_result(msg_res)
        except Exception as exc:
            return WhiteCircleVerdict(
                checked=False,
                flagged=False,
                error=f"WhiteCircle tool check error: {exc}",
            )
