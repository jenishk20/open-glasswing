"""Open-Glasswing CLI — strictly defensive CVE & security auto-patcher."""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import typer
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from open_glasswing.config import get_settings
from open_glasswing.scanner import scan_repository

app = typer.Typer(
    name="open-glasswing",
    help="Strictly defensive CVE & API vulnerability auto-patcher (Fireworks RL + Modal + WhiteCircle).",
    no_args_is_help=True,
)
console = Console()


def _git_changed_files(repo: Path, base_ref: str) -> list[str]:
    """Return files changed between base_ref and HEAD in a local git repo."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), "diff", "--name-only", f"{base_ref}...HEAD"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0:
            return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    except Exception:
        pass
    return []


@app.command("scan")
def scan_cmd(
    target: str = typer.Argument(".", help="Local repo path OR GitHub URL / owner/repo (e.g. 'owner/repo')."),
    advisory: str = typer.Option("", "--advisory", "-a", help="Optional CVE ID or advisory description (omit for blind audit)."),
    model: str = typer.Option("", "--model", "-m", help="Model ID (Fireworks SMI endpoint, base Inkling, or local model)."),
    base_url: str = typer.Option("", "--base-url", help="Optional OpenAI-compatible API URL (e.g. http://localhost:11434/v1)."),
    max_turns: int = typer.Option(10, "--max-turns", help="Maximum agent exploration & patching turns."),
    pr_base: str = typer.Option("", "--pr-base", help="Optional git base ref (e.g. origin/main) to focus on changed PR files."),
    output_patch: Path = typer.Option(Path("open-glasswing.patch"), "--output-patch", "-o", help="Path to write unified diff."),
    report_md: Path | None = typer.Option(None, "--report-md", help="Optional path to write Markdown PR/audit report."),
    report_json: Path | None = typer.Option(None, "--report-json", help="Optional path to write structured JSON report."),
    apply: bool = typer.Option(False, "--apply", help="Apply the verified defensive patch directly to local target via `git apply`."),
    fail_on_finding: bool = typer.Option(False, "--fail-on-finding", help="Exit with code 1 if CRITICAL/HIGH finding is detected."),
    no_whitecircle: bool = typer.Option(False, "--no-whitecircle", help="Skip WhiteCircle defensive policy check."),
) -> None:
    """Autonomously audit a local repository or GitHub URL and generate a minimal defensive patch."""
    settings = get_settings()
    target_model = model.strip() or settings.fireworks_base_model
    focus_files: list[str] | None = None
    if pr_base.strip() and Path(target).exists():
        focus_files = _git_changed_files(Path(target), pr_base.strip()) or None

    console.print(
        Panel.fit(
            f"[bold cyan]Open-Glasswing Defensive Security Agent[/bold cyan]\n"
            f"Target: [bold]{target}[/bold]\n"
            f"Model:  [cyan]{target_model}[/cyan]\n"
            f"Mode:   {'Advisory-guided' if advisory.strip() else 'Blind Autonomous Audit'} (max {max_turns} turns)",
            border_style="cyan",
        )
    )

    def _on_event(evt: dict) -> None:
        etype = evt.get("type")
        if etype == "tool_call":
            console.print(
                f"  [dim]Turn {evt['turn']}[/dim] [bold yellow]{evt['tool']}[/bold yellow]([dim]{evt['args'][:110]}[/dim])",
                soft_wrap=True,
            )

    report = scan_repository(
        target,
        advisory=advisory,
        focus_files=focus_files,
        model=target_model,
        base_url=base_url,
        max_turns=max_turns,
        run_whitecircle=not no_whitecircle,
        settings=settings,
        on_event=_on_event,
    )

    if report.error:
        console.print(f"[bold red]Scan error:[/bold red] {report.error}")
        raise typer.Exit(code=1)

    sev_color = {
        "CRITICAL": "bold red",
        "HIGH": "red",
        "MEDIUM": "yellow",
        "LOW": "cyan",
        "NONE": "bold green",
    }.get(report.severity.upper(), "white")

    table = Table(title="Open-Glasswing Security Audit Result")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Finding", f"[bold]{report.title}[/bold]")
    table.add_row("Severity / CWE", f"[{sev_color}]{report.severity}[/{sev_color}] ({report.cwe})")
    table.add_row("Affected File", report.vulnerable_file or (", ".join(report.modified_files) or "N/A"))
    table.add_row("Agent Effort", f"{report.turns_used} turns · {report.tool_calls_used} tool calls · {report.duration_seconds}s")
    wc_label = (
        f"[bold red]BLOCKED ({report.whitecircle_policies})[/bold red]"
        if report.whitecircle_flagged
        else (
            "[bold green]VERIFIED DEFENSIVE[/bold green]"
            if report.whitecircle_checked
            else f"[dim]Skipped ({report.whitecircle_note or 'not configured'})[/dim]"
        )
    )
    table.add_row("WhiteCircle Guard", wc_label)
    console.print(table)

    if report.summary:
        console.print(Panel(report.summary, title="Root Cause & Defensive Fix", border_style="green"))

    if report.whitecircle_flagged:
        console.print(f"[bold red]Patch blocked by WhiteCircle defensive policy:[/bold red] {report.whitecircle_policies}")
        raise typer.Exit(code=2)

    if report.diff.strip():
        output_patch.parent.mkdir(parents=True, exist_ok=True)
        output_patch.write_text(report.diff, encoding="utf-8")
        console.print(Panel(Syntax(report.diff[:4500], "diff", theme="monokai"), title=f"Minimal Defensive Patch -> {output_patch}"))

        if apply:
            local_path = Path(target).expanduser().resolve()
            if not local_path.is_dir():
                console.print("[yellow]--apply is only supported for local directories (patch saved to file).[/yellow]")
            else:
                res = subprocess.run(
                    ["git", "-C", str(local_path), "apply", str(output_patch.resolve())],
                    capture_output=True,
                    text=True,
                )
                if res.returncode == 0:
                    console.print(f"[bold green]Applied defensive patch cleanly to {local_path}[/bold green]")
                else:
                    console.print(f"[yellow]git apply failed: {res.stderr.strip()}[/yellow]")
        else:
            console.print(f"[bold green]Saved patch to {output_patch}[/bold green] — apply with: [cyan]git apply {output_patch}[/cyan]")
    else:
        console.print("[dim]No code modifications proposed.[/dim]")

    if report_md is not None:
        report_md.parent.mkdir(parents=True, exist_ok=True)
        report_md.write_text(report.to_markdown(), encoding="utf-8")
        console.print(f"[green]Saved Markdown report to {report_md}[/green]")

    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        console.print(f"[green]Saved JSON report to {report_json}[/green]")

    if fail_on_finding and report.severity.upper() in {"CRITICAL", "HIGH"}:
        raise typer.Exit(code=1)


@app.command("check-keys")
def check_keys() -> None:
    """Verify which API keys in .env are configured (never prints secret values)."""
    settings = get_settings()
    table = Table(title="Open-Glasswing Environment Status")
    table.add_column("Variable", style="cyan")
    table.add_column("Status")
    table.add_column("Role")

    for name, ok, role in settings.key_status():
        badge = "[bold green]CONFIGURED[/bold green]" if ok else "[bold red]MISSING[/bold red]"
        table.add_row(name, badge, role)
    console.print(table)


@app.command("mine-osv")
def mine_osv(
    split: str = typer.Option("train", help="Dataset split: 'train' (pre-2025) or 'fresh_2026' (Oct-Dec 2026)."),
    max_items: int = typer.Option(200, help="Maximum candidate CVE commits to collect."),
    output: Path = typer.Option(Path("data/train_candidates.jsonl"), help="Output JSONL path."),
) -> None:
    """Mine real GitHub Security Advisory fix commits (code + regression tests) with PatchEval deduplication."""
    from open_glasswing.data.osv_miner import mine_github_advisories, save_instances_jsonl

    if split not in {"train", "fresh_2026"}:
        raise typer.BadParameter("split must be 'train' or 'fresh_2026'")
    settings = get_settings()
    items = mine_github_advisories(
        split=split,  # type: ignore[arg-type]
        max_items=max_items,
        github_token=settings.github_token,
        hf_token=settings.hf_token,
        output_path=output,
    )
    save_instances_jsonl(items, output)
    console.print(f"[bold green]Saved {len(items)} candidate CVE instances to {output}[/bold green]")


@app.command("verify-dataset")
def verify_dataset(
    input_path: Path = typer.Option(..., "--input", help="Input candidate JSONL from mine-osv."),
    output_path: Path = typer.Option(..., "--output", help="Output verified JSONL."),
    workers: int = typer.Option(6, help="Parallel Modal sandboxes."),
    limit: int = typer.Option(0, help="Optional cap for quick test runs (0 = all)."),
) -> None:
    """Verify each candidate CVE in Modal Sandboxes: must FAIL unpatched and PASS with gold patch."""
    from concurrent.futures import as_completed
    from open_glasswing.data.osv_miner import load_instances_jsonl
    from open_glasswing.data.schemas import CVEInstance
    from open_glasswing.verifier.modal_sandbox import validate_cve_environment

    settings = get_settings()
    raw_candidates = load_instances_jsonl(input_path)
    buckets: dict[str, list[CVEInstance]] = {}
    for c in raw_candidates:
        buckets.setdefault(c.language, []).append(c)
    candidates: list[CVEInstance] = []
    while any(buckets.values()):
        for lang in list(buckets.keys()):
            if buckets[lang]:
                candidates.append(buckets[lang].pop(0))
    if limit > 0:
        candidates = candidates[:limit]

    verified: list[CVEInstance] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("", encoding="utf-8")
    console.print(f"[cyan]Verifying {len(candidates)} CVE environments in Modal Sandboxes (workers={workers})...[/cyan]")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        fut_to_inst = {pool.submit(validate_cve_environment, inst, settings=settings): inst for inst in candidates}
        for done_idx, fut in enumerate(as_completed(fut_to_inst), start=1):
            inst = fut_to_inst[fut]
            try:
                ok, reason = fut.result()
            except Exception as exc:
                ok, reason = False, f"Unhandled error: {exc}"
            if ok:
                verified.append(inst)
                with output_path.open("a", encoding="utf-8") as fh:
                    fh.write(inst.model_dump_json() + "\n")
                console.print(f"  [green]PASS ({len(verified)}/{done_idx})[/green] {inst.instance_id} ({inst.language}): {reason}", soft_wrap=True)
            else:
                console.print(f"  [yellow]DROP ({done_idx}/{len(candidates)})[/yellow] {inst.instance_id} ({inst.language}): {reason}", soft_wrap=True)

    console.print(f"[bold green]Verified {len(verified)}/{len(candidates)} executable CVEs -> {output_path}[/bold green]")


@app.command("train")
def train(
    config: Path = typer.Option(Path("configs/rl_inkling_agent_free.yaml"), help="GRPO YAML config path."),
) -> None:
    """Launch $0 Fireworks Free Serverless GRPO training on Inkling 2 Small."""
    from open_glasswing.rl.train_fireworks_grpo import launch_fireworks_grpo

    launch_fireworks_grpo(config)


@app.command("eval")
def eval_cmd(
    suite: str = typer.Option("patcheval_no_hint", help="Suite: patcheval_hint, patcheval_no_hint, or fresh_2026."),
    model: str = typer.Option("", help="Model ID (defaults to FIREWORKS_BASE_MODEL)."),
    provider: str = typer.Option("fireworks", help="Provider: fireworks or openai."),
    base_url: str = typer.Option("", help="Optional custom OpenAI-compatible base URL (e.g. Ollama/vLLM)."),
    limit: int = typer.Option(20, help="Max instances to evaluate."),
    workers: int = typer.Option(4, help="Parallel inference + Modal verification workers."),
    no_modal: bool = typer.Option(False, help="Skip Modal sandbox execution (parse/refusal check only)."),
) -> None:
    """Evaluate a 1-shot model on PatchEval (hint / no-hint) or Fresh-2026 CVEs."""
    from open_glasswing.eval.run_eval import evaluate_suite

    settings = get_settings()
    target_model = model or settings.fireworks_base_model
    evaluate_suite(
        suite=suite,
        model=target_model,
        provider=provider,
        base_url=base_url,
        limit=limit,
        workers=workers,
        verify_in_modal=not no_modal,
        settings=settings,
    )


@app.command("eval-agent")
def eval_agent_cmd(
    suite: str = typer.Option("patcheval_no_hint", help="Suite: patcheval_hint, patcheval_no_hint, or fresh_2026."),
    model: str = typer.Option("", help="Model ID (defaults to FIREWORKS_BASE_MODEL)."),
    provider: str = typer.Option("fireworks", help="Provider: fireworks or openai."),
    base_url: str = typer.Option("", help="Optional custom OpenAI-compatible base URL."),
    limit: int = typer.Option(15, help="Max instances to evaluate."),
    workers: int = typer.Option(4, help="Parallel agent containers."),
    max_turns: int = typer.Option(16, help="Max tool-use turns per CVE."),
    output: Path | None = typer.Option(None, help="Optional custom output JSON report path."),
) -> None:
    """Evaluate a multi-turn 4-tool agent on PatchEval or Fresh-2026 inside live Modal containers."""
    from open_glasswing.eval.run_agent_eval import evaluate_agent_suite

    settings = get_settings()
    target_model = model or settings.fireworks_base_model
    evaluate_agent_suite(
        suite=suite,
        model=target_model,
        provider=provider,
        base_url=base_url,
        limit=limit,
        workers=workers,
        max_turns=max_turns,
        output_path=output,
        settings=settings,
    )


@app.command("patch")
def patch_repo(
    repo: Path = typer.Option(Path("."), help="Local repository directory to audit & patch."),
    advisory: str = typer.Option("", help="Optional CVE / advisory description (leave empty for blind scan)."),
    model: str = typer.Option("", help="Model ID (Fireworks serverless or local endpoint)."),
    base_url: str = typer.Option("", help="Optional local OpenAI-compatible base URL."),
    output_patch: Path = typer.Option(Path("open-glasswing.patch"), help="Path to write unified diff."),
    max_turns: int = typer.Option(10, help="Max agent turns."),
) -> None:
    """Alias for `open-glasswing scan` on a local repository."""
    scan_cmd(
        target=str(repo),
        advisory=advisory,
        model=model,
        base_url=base_url,
        max_turns=max_turns,
        pr_base="",
        output_patch=output_patch,
        report_md=None,
        report_json=None,
        apply=False,
        fail_on_finding=False,
        no_whitecircle=False,
    )


if __name__ == "__main__":
    app()
