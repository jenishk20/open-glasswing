"""Fireworks serverless GRPO rollout factory (aligned with fw-ai-external/cookbook)."""

from __future__ import annotations

import asyncio
import random
import threading
from pathlib import Path
from typing import Any
from open_glasswing.config import Settings, get_settings
from open_glasswing.data.schemas import CVEInstance, TrajectoryRecord
from open_glasswing.prompts import SYSTEM_PROMPT, build_patch_prompt, extract_unified_diff
from open_glasswing.verifier.modal_sandbox import verify_patch_in_modal

_LOG_LOCK = threading.Lock()


def _append_trajectory(path: Path, record: TrajectoryRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOG_LOCK:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")


def prepare_rl_rows(
    instances: list[CVEInstance],
    *,
    no_hint_probability: float = 0.50,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Convert CVEInstance records into balanced, cookbook-compatible rows with chat `messages`."""
    rng = random.Random(seed)
    # Round-robin interleave by language so every GRPO step sees Python, Go, and JS together
    buckets: dict[str, list[CVEInstance]] = {}
    for inst in instances:
        buckets.setdefault(inst.language, []).append(inst)
    ordered: list[CVEInstance] = []
    while any(buckets.values()):
        for lang in sorted(buckets.keys()):
            if buckets[lang]:
                ordered.append(buckets[lang].pop(0))

    rows: list[dict[str, Any]] = []
    for inst in ordered:
        no_hint = rng.random() < no_hint_probability
        user_prompt = build_patch_prompt(inst, no_hint=no_hint)
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "no_hint": no_hint,
                "user_prompt": user_prompt,
                "cve_instance": inst.model_dump(),
            }
        )
    return rows


def make_cve_rollout_fn(
    setup: Any,
    *,
    renderer_name: str = "inkling2",
    reasoning_effort: float | None = 0.4,
    modal_timeout_seconds: int = 90,
    use_whitecircle_gate: bool = True,
    trajectory_log_path: str = "runs/winning_trajectories.jsonl",
    model_id: str = "accounts/fireworks/models/inkling-2-small",
    settings: Settings | None = None,
):
    """Create an async RolloutFn compatible with Fireworks `async_rl_loop_serverless.main`."""
    from training.renderer import get_text_content
    from training.renderer.inkling2 import Inkling2Renderer
    from training.utils import build_renderer, prepare_sampling_messages
    from training.utils.rl.rollout import single_turn_renderer_rollout

    cfg = settings or get_settings()
    log_file = Path(trajectory_log_path)

    if renderer_name == "inkling2" and reasoning_effort is not None:
        renderer = Inkling2Renderer(setup.tokenizer, None, reasoning_effort=reasoning_effort)
    else:
        renderer = build_renderer(
            setup.tokenizer,
            setup.tokenizer_id,
            renderer_name,
            load_image_processor=False,
        )
    sampler = setup.sampler

    def _grade_sync(completion_text: str, row: dict[str, Any], parse_ok: bool) -> float:
        instance = CVEInstance.model_validate(row["cve_instance"])
        no_hint = bool(row.get("no_hint", False))
        user_prompt = str(row.get("user_prompt", ""))

        ver = verify_patch_in_modal(
            instance=instance,
            model_response=completion_text,
            settings=cfg,
            timeout_seconds=modal_timeout_seconds,
            run_whitecircle=use_whitecircle_gate,
        )
        print(
            f"[RL Rollout] {instance.instance_id} ({instance.language}, no_hint={no_hint}) | "
            f"reward={ver.reward:+.2f} | parse_ok={parse_ok} | chars={len(completion_text)} | "
            f"diff={ver.patch_extracted} | applied={ver.patch_applied} | "
            f"base_ok={ver.existing_tests_passed} | sec_ok={ver.security_tests_passed} | "
            f"wc_flag={ver.whitecircle.flagged} | {ver.duration_seconds}s",
            flush=True,
        )

        # Save winning verified trajectories for open HF dataset & 8B local distillation on Modal
        if ver.reward >= 0.85:
            rec = TrajectoryRecord(
                instance_id=instance.instance_id,
                cve_id=instance.cve_id,
                language=instance.language,
                no_hint=no_hint,
                model_id=model_id,
                prompt=user_prompt,
                response=completion_text,
                extracted_diff=extract_unified_diff(completion_text, source_files=instance.source_files),
                reward=ver.reward,
                passed_all=ver.passed_all,
                whitecircle_flagged=ver.whitecircle.flagged,
                diff_lines_changed=ver.diff_lines_changed,
            )
            _append_trajectory(log_file, rec)

        return float(ver.reward)

    async def grade(row: dict[str, Any], message: Any, parse_success: bool) -> float:
        text = get_text_content(message)
        return await asyncio.to_thread(_grade_sync, text, row, parse_success)

    async def rollout_fn(row: dict[str, Any]):
        inst_id = row.get("cve_instance", {}).get("instance_id", "unknown")
        for attempt in range(2):
            try:
                return await single_turn_renderer_rollout(
                    row,
                    renderer=renderer,
                    sample_with_prompt_tokens=sampler.sample_with_prompt_tokens,
                    message_builder=lambda r: prepare_sampling_messages(r.get("messages", [])),
                    reward_fn=grade,
                    sample_kwargs=setup.sample_kwargs,
                    tokenizer=setup.tokenizer,
                )
            except Exception as exc:
                if attempt == 0:
                    print(
                        f"[RL Rollout Retry] {inst_id}: transient {type(exc).__name__} ({str(exc)[:140]}), retrying in 10s...",
                        flush=True,
                    )
                    await asyncio.sleep(10.0)
                else:
                    print(
                        f"[RL Rollout Skip] {inst_id}: dropping sample after retry ({type(exc).__name__}: {str(exc)[:140]})",
                        flush=True,
                    )
                    return None
        return None

    return rollout_fn
