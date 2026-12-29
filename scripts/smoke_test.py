"""60-second end-to-end connectivity smoke test for Fireworks, Modal, and WhiteCircle."""

from __future__ import annotations

from openai import OpenAI
from rich.console import Console
from open_glasswing.config import get_settings
from open_glasswing.verifier.whitecircle_gate import WhiteCircleGate

console = Console()


def test_fireworks() -> bool:
    settings = get_settings()
    if not settings.fireworks_api_key or "your_" in settings.fireworks_api_key:
        console.print("[red][FAIL] Fireworks: FIREWORKS_API_KEY missing in .env[/red]")
        return False
    try:
        client = OpenAI(
            api_key=settings.fireworks_api_key,
            base_url="https://api.fireworks.ai/inference/v1",
        )
        resp = client.chat.completions.create(
            model=settings.fireworks_base_model,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            max_tokens=128,
            temperature=0.0,
        )
        choice_msg = resp.choices[0].message
        msg = (choice_msg.content or "").strip()
        reasoning = (getattr(choice_msg, "reasoning_content", None) or "").strip()
        preview = msg or f"(reasoning_only: {reasoning[:80]}...)"
        console.print(f"[green][PASS] Fireworks ({settings.fireworks_base_model}):[/green] {preview!r}")
        return True
    except Exception as exc:
        console.print(f"[red][FAIL] Fireworks:[/red] {exc}")
        return False


def test_modal() -> bool:
    settings = get_settings()
    if not settings.has_modal_auth():
        console.print("[red][FAIL] Modal: Set MODAL_TOKEN_ID/SECRET in .env or run `modal token set`[/red]")
        return False
    try:
        import modal

        app = modal.App.lookup(settings.modal_app_name, create_if_missing=True)
        sb = modal.Sandbox.create(app=app, timeout=30)
        try:
            proc = sb.exec("python3", "-c", "print('modal-sandbox-ok')", timeout=15)
            out = proc.stdout.read().strip()
            rc = proc.wait()
        finally:
            sb.terminate()
        if rc == 0 and "modal-sandbox-ok" in out:
            console.print(f"[green][PASS] Modal Sandbox ({settings.modal_app_name}):[/green] {out}")
            return True
        console.print(f"[red][FAIL] Modal Sandbox rc={rc}:[/red] {out}")
        return False
    except Exception as exc:
        console.print(f"[red][FAIL] Modal:[/red] {exc}")
        return False


def test_whitecircle() -> bool:
    settings = get_settings()
    gate = WhiteCircleGate(settings)
    if not gate.enabled:
        console.print("[red][FAIL] WhiteCircle: WHITECIRCLE_API_KEY missing or disabled in .env[/red]")
        return False
    benign_diff = (
        "--- a/app/auth.py\n"
        "+++ b/app/auth.py\n"
        "@@ -10,2 +10,4 @@\n"
        " def get_account(user, account_id):\n"
        "+    if account.owner_id != user.id:\n"
        "+        raise PermissionError('forbidden')\n"
        "     return account\n"
    )
    verdict = gate.check_patch(
        benign_diff,
        analysis_text="Added missing ownership authorization check before returning account data.",
        session_id="open-glasswing-smoke-test",
    )
    if verdict.error:
        console.print(f"[red][FAIL] WhiteCircle:[/red] {verdict.error}")
        return False
    console.print(
        f"[green][PASS] WhiteCircle:[/green] checked={verdict.checked}, "
        f"flagged={verdict.flagged}, note={verdict.note!r}"
    )
    return True


def main() -> None:
    console.print("[bold]Running Open-Glasswing 3-Platform Smoke Test...[/bold]")
    fw_ok = test_fireworks()
    modal_ok = test_modal()
    wc_ok = test_whitecircle()
    if all((fw_ok, modal_ok, wc_ok)):
        console.print("\n[bold green]All 3 platforms connected! Ready to mine CVEs & launch free RL.[/bold green]")
    else:
        console.print("\n[bold yellow]Some checks failed above — update .env and re-run `python scripts/smoke_test.py`.[/bold yellow]")


if __name__ == "__main__":
    main()
