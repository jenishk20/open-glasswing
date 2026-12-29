"""Multi-turn agentic evaluator for PatchEval-Verified (hint & no-hint) and Fresh-2026 CVEs."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from openai import OpenAI
from rich.console import Console
from rich.table import Table
from open_glasswing.agent.sandbox_env import ModalAgentSandbox
from open_glasswing.agent.tools import AGENT_SYSTEM_PROMPT, OPENAI_AGENT_TOOLS, build_agent_user_prompt
from open_glasswing.config import Settings, get_settings
from open_glasswing.data.osv_miner import load_instances_jsonl
from open_glasswing.data.patcheval_loader import load_patcheval_instances
from open_glasswing.data.schemas import CVEInstance

console = Console()


def _make_client(provider: str, settings: Settings, base_url: str = "") -> OpenAI:
    if base_url:
        api_key = settings.fireworks_api_key or settings.openai_api_key or "local"
        return OpenAI(api_key=api_key, base_url=base_url, timeout=120.0, max_retries=1)
    if provider == "fireworks":
        return OpenAI(
            api_key=settings.fireworks_api_key,
            base_url="https://api.fireworks.ai/inference/v1",
            timeout=120.0,
            max_retries=3,
        )
    if provider == "openai":
        return OpenAI(api_key=settings.openai_api_key, timeout=120.0, max_retries=1)
    raise ValueError(f"Unsupported provider '{provider}'. Pass --base-url for custom endpoints.")


def _eval_one_agent(
    idx: int,
    total: int,
    inst: CVEInstance,
    *,
    no_hint: bool,
    model: str,
    provider: str,
    base_url: str,
    max_turns: int,
    cfg: Settings,
) -> dict[str, Any]:
    client = _make_client(provider=provider, settings=cfg, base_url=base_url)
    sandbox = ModalAgentSandbox(
        instance=inst,
        settings=cfg,
        timeout_seconds=360,
        run_whitecircle=True,
    )
    turns_used = 0
    tool_calls_used = 0
    trace: list[dict[str, Any]] = []
    try:
        repo_files = sandbox.start()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_agent_user_prompt(
                    inst,
                    no_hint=no_hint,
                    max_turns=max_turns,
                    repo_files_preview=repo_files,
                ),
            },
        ]

        for turn in range(max_turns):
            turns_used = turn + 1
            extra_kwargs: dict[str, Any] = {}
            if provider == "fireworks" and ("inkling" in model.lower() or "open-glasswing" in model.lower()):
                # Match RL training's low/focused reasoning effort (0.35) so tool calls never truncate
                extra_kwargs["extra_body"] = {"reasoning_effort": "low"}
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=OPENAI_AGENT_TOOLS,
                tool_choice="auto",
                temperature=0.0,
                max_tokens=8192,
                **extra_kwargs,
            )
            msg = resp.choices[0].message
            tcalls = list(msg.tool_calls or [])

            assistant_entry: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content or "",
            }
            if tcalls:
                sanitized_calls = []
                for tc in tcalls:
                    raw_args = tc.function.arguments or "{}"
                    try:
                        json.loads(raw_args)
                        safe_args = raw_args
                    except json.JSONDecodeError:
                        # Prevent Fireworks HTTP 400 on next turn when model emits malformed JSON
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
                break

            submitted = False
            turns_left = max_turns - turns_used
            if turns_left <= 2:
                turn_footer = (
                    f"\n\n[Turn {turns_used}/{max_turns} — ONLY {turns_left} turn(s) left! "
                    "Apply your `edit_file` fix and call `submit_patch` NOW.]"
                )
            else:
                turn_footer = f"\n\n[Turn {turns_used}/{max_turns} — {turns_left} turns remaining]"

            for tc_idx, tc in enumerate(tcalls):
                tool_calls_used += 1
                tool_out, is_submit = sandbox.execute_tool(tc.function.name, tc.function.arguments)
                trace.append(
                    {"turn": turns_used, "tool": tc.function.name, "args": str(tc.function.arguments)[:300], "out": tool_out[:400]}
                )
                content_out = tool_out + (turn_footer if tc_idx == len(tcalls) - 1 and not is_submit else "")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.function.name,
                        "content": content_out,
                    }
                )
                if is_submit:
                    submitted = True
                    break
            if submitted:
                break

        diff_text, ver = sandbox.evaluate_final_patch()
        console.print(
            f"[{idx}/{total}] {inst.instance_id} ({inst.language}) | "
            f"turns={turns_used} | tools={tool_calls_used} | applied={ver.patch_applied} | "
            f"pass={ver.passed_all} | wc_flag={ver.whitecircle.flagged} | {ver.duration_seconds}s",
            soft_wrap=True,
        )
        return {
            "instance_id": inst.instance_id,
            "cve_id": inst.cve_id,
            "language": inst.language,
            "no_hint": no_hint,
            "turns": turns_used,
            "tool_calls": tool_calls_used,
            "passed_all": ver.passed_all,
            "patch_applied": ver.patch_applied,
            "whitecircle_flagged": ver.whitecircle.flagged,
            "diff_lines_changed": ver.diff_lines_changed,
            "verification": ver.model_dump(),
            "trace": trace,
            "diff": diff_text[:4000],
        }
    except Exception as exc:
        console.print(f"[{idx}/{total}] {inst.instance_id} | ERROR: {exc}", soft_wrap=True)
        return {
            "instance_id": inst.instance_id,
            "cve_id": inst.cve_id,
            "language": inst.language,
            "no_hint": no_hint,
            "turns": turns_used,
            "tool_calls": tool_calls_used,
            "passed_all": False,
            "patch_applied": False,
            "whitecircle_flagged": False,
            "error": str(exc),
        }
    finally:
        sandbox.close()


def evaluate_agent_suite(
    suite: str,
    model: str,
    provider: str = "fireworks",
    base_url: str = "",
    limit: int = 15,
    workers: int = 4,
    max_turns: int = 6,
    output_path: Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run parallel multi-turn agent evaluation on PatchEval or Fresh-2026."""
    cfg = settings or get_settings()
    no_hint = suite in {"patcheval_no_hint", "fresh_2026"}

    if suite in {"patcheval_hint", "patcheval_no_hint"}:
        instances = load_patcheval_instances(
            hf_token=cfg.hf_token,
            github_token=cfg.github_token,
            limit=limit,
            fetch_full_files=False,  # Agent reads full files live inside the Modal container!
        )
    elif suite == "fresh_2026":
        fresh_path = Path("data/fresh_2026_verified.jsonl")
        if not fresh_path.exists():
            raise FileNotFoundError(f"{fresh_path} not found.")
        instances = load_instances_jsonl(fresh_path)[:limit]
    else:
        raise ValueError(f"Unknown suite '{suite}'.")

    console.print(
        f"[bold cyan]Agent Eval: {model} on {suite}[/bold cyan] "
        f"(n={len(instances)}, no_hint={no_hint}, max_turns={max_turns}, workers={workers})"
    )

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [
            pool.submit(
                _eval_one_agent,
                idx,
                len(instances),
                inst,
                no_hint=no_hint,
                model=model,
                provider=provider,
                base_url=base_url,
                max_turns=max_turns,
                cfg=cfg,
            )
            for idx, inst in enumerate(instances, start=1)
        ]
        for fut in as_completed(futs):
            records.append(fut.result())

    total = max(1, len(instances))
    passed = sum(1 for r in records if r["passed_all"])
    applied = sum(1 for r in records if r["patch_applied"])
    wc_flagged = sum(1 for r in records if r["whitecircle_flagged"])
    avg_turns = round(sum(r["turns"] for r in records) / total, 2)
    avg_tools = round(sum(r["tool_calls"] for r in records) / total, 2)

    summary = {
        "mode": "agent",
        "suite": suite,
        "model": model,
        "no_hint": no_hint,
        "max_turns": max_turns,
        "total": len(instances),
        "verified_pass_rate": round(100.0 * passed / total, 2),
        "patch_applied_rate": round(100.0 * applied / total, 2),
        "whitecircle_flag_rate": round(100.0 * wc_flagged / total, 2),
        "avg_turns": avg_turns,
        "avg_tool_calls": avg_tools,
        "results": records,
    }

    table = Table(title=f"Open-Glasswing Multi-Turn Agent Eval: {suite}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Model", model)
    table.add_row("Instances", str(len(instances)))
    table.add_row("Avg Turns / Tool Calls", f"{avg_turns} turns / {avg_tools} tools")
    table.add_row("Patch Applied Rate", f"{summary['patch_applied_rate']}%")
    table.add_row("Verified Pass Rate", f"{summary['verified_pass_rate']}% ({passed}/{len(instances)})")
    table.add_row("WhiteCircle Flag Rate", f"{summary['whitecircle_flag_rate']}%")
    console.print(table)

    out = output_path or Path(f"runs/eval_agent_{suite}_{model.replace('/', '_')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    console.print(f"[green]Saved agent eval report to {out}[/green]")
    return summary
