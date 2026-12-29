"""Multi-turn tool-calling GRPO rollout for Fireworks `async_rl_loop_serverless` (TITO + Modal + WhiteCircle)."""

from __future__ import annotations

import asyncio
import json
import random
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from open_glasswing.agent.sandbox_env import ModalAgentSandbox
from open_glasswing.agent.tools import AGENT_SYSTEM_PROMPT, AGENT_TOOL_SPECS, build_agent_user_prompt
from open_glasswing.config import Settings, get_settings
from open_glasswing.data.schemas import CVEInstance

_LOG_LOCK = threading.Lock()


def _append_agent_trajectory(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOG_LOCK:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def prepare_agent_rl_rows(
    instances: list[CVEInstance],
    *,
    no_hint_probability: float = 0.50,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Interleave Go/Python/JS CVEs evenly for multi-turn agentic GRPO."""
    rng = random.Random(seed)
    buckets: dict[str, list[CVEInstance]] = {}
    for inst in instances:
        buckets.setdefault(inst.language, []).append(inst)
    ordered: list[CVEInstance] = []
    while any(buckets.values()):
        for lang in sorted(buckets.keys()):
            if buckets[lang]:
                ordered.append(buckets[lang].pop(0))

    return [
        {
            "no_hint": rng.random() < no_hint_probability,
            "cve_instance": inst.model_dump(),
        }
        for inst in ordered
    ]


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


def make_agent_rollout_fn(
    setup: Any,
    *,
    renderer_name: str = "inkling2",
    reasoning_effort: float | None = 0.35,
    max_turns: int = 6,
    max_prompt_tokens: int = 28_000,
    modal_timeout_seconds: int = 360,
    use_whitecircle_gate: bool = True,
    trajectory_log_path: str = "runs/winning_agent_trajectories.jsonl",
    model_id: str = "accounts/fireworks/models/inkling-2-small",
    settings: Settings | None = None,
):
    """Build multi-turn tool-calling RolloutFn compatible with Fireworks `async_rl_loop_serverless`."""
    from fireworks.training.sdk.routing import concat_routing, routing_has_gaps
    from training.renderer.inkling2 import Inkling2Renderer
    from training.utils import build_renderer
    from training.utils.rl.rollout import RolloutRun, RolloutSample, model_input_to_token_ids
    from training.utils.rl.rollout.renderer import _completion_logprobs_from_sampled_completion
    from training.utils.rl.router_replay import reference_gaps, require_references

    cfg = settings or get_settings()
    log_file = Path(trajectory_log_path)
    sampler = setup.sampler
    tokenizer = setup.tokenizer

    if renderer_name == "inkling2" and reasoning_effort is not None:
        renderer = Inkling2Renderer(tokenizer, None, reasoning_effort=reasoning_effort)
    else:
        renderer = build_renderer(tokenizer, setup.tokenizer_id, renderer_name, load_image_processor=False)

    sample_kwargs = dict(setup.sample_kwargs)
    sample_kwargs.pop("logprobs", None)
    sample_kwargs.pop("return_token_ids", None)
    router_replay_requested = bool(sample_kwargs.get("include_routing_matrix"))
    router_replay_completion_only = router_replay_requested and not bool(sample_kwargs.get("echo", False))

    stop_ids = renderer.get_stop_sequences()
    stop_strings = [
        tokenizer.decode([s], skip_special_tokens=False) if isinstance(s, int) else str(s)
        for s in stop_ids
    ]

    async def rollout_fn(row: dict[str, Any]):
        instance = CVEInstance.model_validate(row["cve_instance"])
        no_hint = bool(row.get("no_hint", False))

        sandbox = ModalAgentSandbox(
            instance=instance,
            settings=cfg,
            timeout_seconds=modal_timeout_seconds,
            run_whitecircle=use_whitecircle_gate,
        )
        try:
            repo_files = await asyncio.to_thread(sandbox.start)
        except Exception as exc:
            print(f"[Agent RL Skip] {instance.instance_id}: sandbox start failed ({str(exc)[:140]})", flush=True)
            await asyncio.to_thread(sandbox.close)
            return None

        segments: list[dict[str, Any]] = []
        trace_log: list[dict[str, Any]] = []
        num_tool_calls = 0
        last_text = ""

        try:
            messages: list[dict[str, Any]] = list(
                renderer.create_conversation_prefix_with_tools(list(AGENT_TOOL_SPECS), AGENT_SYSTEM_PROMPT)
            )
            opening_prompt = build_agent_user_prompt(
                instance,
                no_hint=no_hint,
                max_turns=max_turns,
                repo_files_preview=repo_files,
            )
            messages.append({"role": "user", "content": opening_prompt})

            for turn_idx in range(max_turns):
                model_input = renderer.build_generation_prompt(messages)
                prompt_ids = model_input_to_token_ids(model_input)
                if len(prompt_ids) > max_prompt_tokens:
                    break

                # Retry once on transient Fireworks free-tier stream error
                completions = None
                for attempt in range(2):
                    try:
                        completions = await sampler.sample_with_prompt_tokens(
                            prompt_ids,
                            n=1,
                            stop=stop_strings,
                            logprobs=True,
                            return_token_ids=True,
                            **sample_kwargs,
                        )
                        break
                    except Exception as exc:
                        if attempt == 0:
                            await asyncio.sleep(8.0)
                        else:
                            print(
                                f"[Agent RL Skip] {instance.instance_id} turn={turn_idx+1}: "
                                f"{type(exc).__name__}: {str(exc)[:140]}",
                                flush=True,
                            )
                            return None

                if not completions:
                    return None

                completion = completions[0]
                prompt_len = int(completion.prompt_len)
                out_tokens = [int(t) for t in completion.full_tokens[prompt_len:]]
                if not out_tokens:
                    return None

                sampling_logprobs = _completion_logprobs_from_sampled_completion(
                    completion,
                    prompt_len=prompt_len,
                    completion_len=len(out_tokens),
                    attr="sampling_logprobs",
                    source="sampling_logprobs",
                    required=True,
                )
                raw_logprobs = _completion_logprobs_from_sampled_completion(
                    completion,
                    prompt_len=prompt_len,
                    completion_len=len(out_tokens),
                    attr="inference_logprobs",
                    source="raw inference logprobs",
                    required=True,
                )
                if sampling_logprobs is None or raw_logprobs is None:
                    return None

                routing_matrices = require_references(getattr(completion, "routing_matrices", None))
                if router_replay_requested:
                    if not routing_matrices or routing_has_gaps(routing_matrices):
                        return None
                    expected_routes = (
                        len(out_tokens) if router_replay_completion_only else prompt_len + len(out_tokens) - 1
                    )
                    if len(routing_matrices) != expected_routes:
                        return None

                finish_reason = str(getattr(completion, "finish_reason", "stop"))
                segments.append(
                    {
                        "model_input": model_input,
                        "prompt_ids": prompt_ids,
                        "out_tokens": out_tokens,
                        "sampling_logprobs": sampling_logprobs,
                        "raw_logprobs": raw_logprobs,
                        "routing_matrices": routing_matrices,
                        "captures": {
                            key: concat_routing(reference_gaps(prompt_len - 1), require_references(refs))
                            for key in ("top_sampling_references", "sampling_mask_references", "sample_extra_references")
                            if (refs := getattr(completion, key, None)) is not None
                        },
                        "finish_reason": finish_reason,
                    }
                )

                parsed_message, _termination = renderer.parse_response(out_tokens)
                if parsed_message.get("unparsed_tool_calls"):
                    break
                tool_calls = list(parsed_message.get("tool_calls") or [])
                last_text = _message_text(parsed_message)
                messages.append(parsed_message)

                if not tool_calls:
                    # Model stopped calling tools — end episode & grade current repo state
                    break

                submitted = False
                turns_left = max_turns - (turn_idx + 1)
                if turns_left <= 2:
                    turn_footer = (
                        f"\n\n[Turn {turn_idx + 1}/{max_turns} — ONLY {turns_left} turn(s) left! "
                        "Apply your `edit_file` fix and call `submit_patch` NOW — empty diff gets -0.25 penalty.]"
                    )
                else:
                    turn_footer = f"\n\n[Turn {turn_idx + 1}/{max_turns} — {turns_left} turns remaining]"

                for tc_idx, tool_call in enumerate(tool_calls):
                    fn = getattr(tool_call, "function", None)
                    tname = str(getattr(fn, "name", "") or "")
                    targs = getattr(fn, "arguments", "") or "{}"
                    call_id = str(getattr(tool_call, "id", "") or f"call_{turn_idx}_{tc_idx}")
                    num_tool_calls += 1

                    try:
                        tool_out, is_submit = await asyncio.to_thread(sandbox.execute_tool, tname, targs)
                    except Exception as exc:
                        print(
                            f"[Agent RL Skip] {instance.instance_id} turn={turn_idx+1} tool={tname}: "
                            f"{type(exc).__name__}: {str(exc)[:140]}",
                            flush=True,
                        )
                        return None
                    trace_log.append(
                        {"turn": turn_idx + 1, "tool": tname, "args": str(targs)[:500], "out": tool_out[:600]}
                    )
                    content_out = tool_out + (turn_footer if tc_idx == len(tool_calls) - 1 and not is_submit else "")
                    messages.append(
                        {
                            "role": "tool",
                            "name": tname,
                            "content": content_out,
                            "tool_call_id": call_id,
                        }
                    )
                    if is_submit:
                        submitted = True
                        break

                if submitted:
                    break

            if not segments:
                return None

            try:
                diff_text, ver = await asyncio.to_thread(sandbox.evaluate_final_patch, penalize_empty_diff=True)
            except Exception as exc:
                print(
                    f"[Agent RL Skip] {instance.instance_id} eval failed: {type(exc).__name__}: {str(exc)[:140]}",
                    flush=True,
                )
                return None
            print(
                f"[Agent RL Rollout] {instance.instance_id} ({instance.language}, no_hint={no_hint}) | "
                f"reward={ver.reward:+.2f} | turns={len(segments)} | tools={num_tool_calls} | "
                f"base_ok={ver.existing_tests_passed} | sec_ok={ver.security_tests_passed} | "
                f"wc_flag={ver.whitecircle.flagged} | {ver.duration_seconds}s",
                flush=True,
            )

            if ver.reward >= 0.85:
                _append_agent_trajectory(
                    log_file,
                    {
                        "instance_id": instance.instance_id,
                        "cve_id": instance.cve_id,
                        "language": instance.language,
                        "no_hint": no_hint,
                        "model_id": model_id,
                        "turns": len(segments),
                        "num_tool_calls": num_tool_calls,
                        "reward": ver.reward,
                        "diff": diff_text,
                        "trace": trace_log,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                )

            rollout_samples = [
                RolloutSample(
                    tokens=seg["prompt_ids"] + seg["out_tokens"],
                    logprobs=([0.0] * len(seg["prompt_ids"]) + seg["sampling_logprobs"]),
                    loss_mask=[0] * len(seg["prompt_ids"]) + [1] * len(seg["out_tokens"]),
                    reward=float(ver.reward),
                    finish_reason=seg["finish_reason"],
                    text=last_text,
                    prompt_model_input=seg["model_input"],
                    routing_matrices=seg["routing_matrices"],
                    **seg["captures"],
                    raw_logprobs=([0.0] * len(seg["prompt_ids"]) + seg["raw_logprobs"]),
                )
                for seg in segments
            ]
            return RolloutRun(
                segments=rollout_samples,
                metadata={
                    "num_turns": len(segments),
                    "num_tool_calls": num_tool_calls,
                    "passed_all": bool(ver.passed_all),
                    "no_hint": bool(no_hint),
                },
            )
        finally:
            await asyncio.to_thread(sandbox.close)

    return rollout_fn
