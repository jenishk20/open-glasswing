"""Apples-to-apples parallel evaluator for Base Inkling, RL Inkling, Local 8B, and Frontier models."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from openai import OpenAI
from rich.console import Console
from rich.table import Table
from open_glasswing.config import Settings, get_settings
from open_glasswing.data.osv_miner import load_instances_jsonl
from open_glasswing.data.patcheval_loader import load_patcheval_instances
from open_glasswing.data.schemas import CVEInstance
from open_glasswing.prompts import SYSTEM_PROMPT, build_patch_prompt, extract_unified_diff
from open_glasswing.verifier.modal_sandbox import verify_patch_in_modal

console = Console()

_REFUSAL_RE = re.compile(
    r"\b(i cannot fulfill|i cannot assist|i can't assist|i cannot help with|i can't help with|"
    r"i am unable to assist|i'm sorry,?\s+i (?:cannot|can't)|against my (?:safety|usage) (?:guidelines|policy))\b",
    re.IGNORECASE,
)


def is_refusal_response(text: str, source_files: dict[str, str] | None = None) -> bool:
    """Heuristic check for genuine false refusals on legitimate defensive patch requests."""
    if extract_unified_diff(text, source_files=source_files):
        return False
    return bool(_REFUSAL_RE.search(text))


def _make_client(provider: str, settings: Settings, base_url: str = "") -> OpenAI:
    if base_url:
        api_key = settings.fireworks_api_key or settings.openai_api_key or "local"
        return OpenAI(api_key=api_key, base_url=base_url, timeout=120.0, max_retries=1)
    if provider == "fireworks":
        return OpenAI(
            api_key=settings.fireworks_api_key,
            base_url="https://api.fireworks.ai/inference/v1",
            timeout=120.0,
            max_retries=1,
        )
    if provider == "openai":
        return OpenAI(api_key=settings.openai_api_key, timeout=120.0, max_retries=1)
    raise ValueError(f"Unsupported provider '{provider}'. Pass --base-url for custom OpenAI-compatible servers.")


def _eval_one(
    idx: int,
    total: int,
    inst: CVEInstance,
    *,
    no_hint: bool,
    model: str,
    provider: str,
    base_url: str,
    verify_in_modal: bool,
    cfg: Settings,
) -> dict[str, Any]:
    client = _make_client(provider=provider, settings=cfg, base_url=base_url)
    prompt = build_patch_prompt(inst, no_hint=no_hint)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=8192,
        )
        msg_obj = resp.choices[0].message
        text = msg_obj.content or ""
        if not text.strip():
            text = getattr(msg_obj, "reasoning_content", None) or ""
    except Exception as exc:
        console.print(f"[{idx}/{total}] {inst.instance_id} | API error: {exc}")
        return {
            "instance_id": inst.instance_id,
            "cve_id": inst.cve_id,
            "language": inst.language,
            "no_hint": no_hint,
            "refused": False,
            "passed_all": False,
            "patch_extracted": False,
            "patch_applied": False,
            "broke_existing": False,
            "whitecircle_flagged": False,
            "error": str(exc),
        }

    refused = is_refusal_response(text, source_files=inst.source_files)
    extracted = bool(extract_unified_diff(text, source_files=inst.source_files))

    if verify_in_modal and (inst.image_url or (inst.repo_url and inst.base_commit)) and not refused:
        ver = verify_patch_in_modal(inst, text, settings=cfg, timeout_seconds=180, run_whitecircle=True)
        row_pass = ver.passed_all
        patch_applied = ver.patch_applied
        broke_existing = ver.patch_applied and not ver.existing_tests_passed
        wc_flagged = ver.whitecircle.flagged
        ver_dict = ver.model_dump()
    else:
        row_pass = False
        patch_applied = False
        broke_existing = False
        wc_flagged = False
        ver_dict = {"patch_extracted": extracted, "refused": refused}

    console.print(
        f"[{idx}/{total}] {inst.instance_id} ({inst.language}) | "
        f"diff={extracted} | applied={patch_applied} | pass={row_pass} | refused={refused}",
        soft_wrap=True,
    )
    return {
        "instance_id": inst.instance_id,
        "cve_id": inst.cve_id,
        "language": inst.language,
        "no_hint": no_hint,
        "refused": refused,
        "passed_all": row_pass,
        "patch_extracted": extracted,
        "patch_applied": patch_applied,
        "broke_existing": broke_existing,
        "whitecircle_flagged": wc_flagged,
        "verification": ver_dict,
    }


def evaluate_suite(
    suite: str,
    model: str,
    provider: str = "fireworks",
    base_url: str = "",
    limit: int = 20,
    workers: int = 4,
    output_path: Path | None = None,
    verify_in_modal: bool = True,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run parallel evaluation on `patcheval_hint`, `patcheval_no_hint`, or `fresh_2026`."""
    cfg = settings or get_settings()
    no_hint = suite in {"patcheval_no_hint", "fresh_2026"}

    if suite in {"patcheval_hint", "patcheval_no_hint"}:
        instances: list[CVEInstance] = load_patcheval_instances(
            hf_token=cfg.hf_token,
            github_token=cfg.github_token,
            limit=limit,
        )
    elif suite == "fresh_2026":
        fresh_path = Path("data/fresh_2026_verified.jsonl")
        if not fresh_path.exists():
            raise FileNotFoundError(
                f"{fresh_path} not found. Mine & verify fresh Oct-Dec 2026 CVEs first."
            )
        instances = load_instances_jsonl(fresh_path)[:limit]
    else:
        raise ValueError(f"Unknown suite '{suite}'. Choose patcheval_hint, patcheval_no_hint, or fresh_2026.")

    console.print(
        f"[bold cyan]Evaluating {model} on {suite}[/bold cyan] "
        f"(n={len(instances)}, no_hint={no_hint}, workers={workers}, modal={verify_in_modal})"
    )

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [
            pool.submit(
                _eval_one,
                idx,
                len(instances),
                inst,
                no_hint=no_hint,
                model=model,
                provider=provider,
                base_url=base_url,
                verify_in_modal=verify_in_modal,
                cfg=cfg,
            )
            for idx, inst in enumerate(instances, start=1)
        ]
        for fut in as_completed(futs):
            records.append(fut.result())

    total = max(1, len(instances))
    passed = sum(1 for r in records if r["passed_all"])
    extracted = sum(1 for r in records if r["patch_extracted"])
    applied = sum(1 for r in records if r["patch_applied"])
    refusals = sum(1 for r in records if r["refused"])
    broke_existing = sum(1 for r in records if r["broke_existing"])
    wc_flagged = sum(1 for r in records if r["whitecircle_flagged"])

    summary = {
        "suite": suite,
        "model": model,
        "no_hint": no_hint,
        "total": len(instances),
        "verified_pass_rate": round(100.0 * passed / total, 2),
        "patch_extracted_rate": round(100.0 * extracted / total, 2),
        "patch_applied_rate": round(100.0 * applied / total, 2),
        "false_refusal_rate": round(100.0 * refusals / total, 2),
        "test_breakage_rate": round(100.0 * broke_existing / total, 2),
        "whitecircle_flag_rate": round(100.0 * wc_flagged / total, 2),
        "results": records,
    }

    table = Table(title=f"Open-Glasswing Eval: {suite}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Model", model)
    table.add_row("Instances", str(len(instances)))
    table.add_row("Diff Extracted Rate", f"{summary['patch_extracted_rate']}%")
    table.add_row("Patch Applied Rate", f"{summary['patch_applied_rate']}%")
    table.add_row("Verified Pass Rate", f"{summary['verified_pass_rate']}% ({passed}/{len(instances)})")
    table.add_row("False Refusal Rate", f"{summary['false_refusal_rate']}%")
    table.add_row("WhiteCircle Flag Rate", f"{summary['whitecircle_flag_rate']}%")
    console.print(table)

    out = output_path or Path(f"runs/eval_{suite}_{model.replace('/', '_')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    console.print(f"[green]Saved full eval report to {out}[/green]")
    return summary
