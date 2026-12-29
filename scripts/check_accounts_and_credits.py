"""Comprehensive check of API keys, live connectivity, and account/credit info (never prints secrets)."""

from __future__ import annotations

import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path


def _load_env(env_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def _http_json(url: str, headers: dict[str, str], data: dict | None = None, timeout: int = 20) -> tuple[int, dict | list | str]:
    body = json.dumps(data).encode("utf-8") if data is not None else None
    req = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw[:400]
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw[:400]
    except Exception as exc:
        return -1, str(exc)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    env = _load_env(root / ".env")
    for k, v in env.items():
        if v and "your_" not in v and not v.endswith("_here"):
            os.environ.setdefault(k, v)

    print("=== 1. FIREWORKS AI ===")
    fw_key = env.get("FIREWORKS_API_KEY", "")
    fw_acct = env.get("FIREWORKS_ACCOUNT_ID", "")
    fw_model = env.get("FIREWORKS_BASE_MODEL", "accounts/fireworks/models/inkling-2-small")
    fw_headers = {"Authorization": f"Bearer {fw_key}", "Content-Type": "application/json"}

    # Account / billing / models check
    for endpoint in (
        f"https://api.fireworks.ai/v1/accounts/{fw_acct}",
        f"https://api.fireworks.ai/v1/accounts/{fw_acct}/billing/summary?granularity=GRANULARITY_UNSPECIFIED",
        f"https://api.fireworks.ai/v1/accounts/{fw_acct}/quotas",
        f"https://api.fireworks.ai/v1/accounts/{fw_acct}/models?pageSize=5",
    ):
        code, payload = _http_json(endpoint, fw_headers)
        short = endpoint.replace("https://api.fireworks.ai/v1/", "")
        print(f"  GET {short} -> HTTP {code} | {str(payload)[:280]}")

    # Inference ping on Inkling 2 Small
    code, payload = _http_json(
        "https://api.fireworks.ai/inference/v1/chat/completions",
        fw_headers,
        data={
            "model": fw_model,
            "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
            "max_tokens": 128,
            "temperature": 0.0,
        },
        timeout=30,
    )
    if code == 200 and isinstance(payload, dict):
        msg_obj = payload["choices"][0]["message"]
        msg = msg_obj.get("content") or ""
        reasoning = (msg_obj.get("reasoning_content") or "")[:60]
        print(f"  Inference ({fw_model}) -> PASS | content={msg!r} | reasoning={reasoning!r}")
    else:
        print(f"  Inference ({fw_model}) -> HTTP {code} | {str(payload)[:300]}")

    print("\n=== 2. GITHUB ===")
    gh_key = env.get("GITHUB_TOKEN", "")
    gh_headers = {
        "Authorization": f"Bearer {gh_key}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "open-glasswing-check",
    }
    code, user_data = _http_json("https://api.github.com/user", gh_headers)
    if code == 200 and isinstance(user_data, dict):
        print(f"  User -> PASS | login={user_data.get('login')}")
    else:
        print(f"  User -> HTTP {code} | {str(user_data)[:200]}")
    code, rate_data = _http_json("https://api.github.com/rate_limit", gh_headers)
    if code == 200 and isinstance(rate_data, dict):
        core = rate_data.get("resources", {}).get("core", {})
        print(f"  Rate limit -> {core.get('remaining')}/{core.get('limit')} remaining")

    print("\n=== 3. HUGGING FACE ===")
    hf_key = env.get("HF_TOKEN", "")
    code, hf_data = _http_json(
        "https://huggingface.co/api/whoami-v2",
        {"Authorization": f"Bearer {hf_key}"},
    )
    if code == 200 and isinstance(hf_data, dict):
        auth_type = hf_data.get("auth", {}).get("accessToken", {}).get("role")
        print(f"  Whoami -> PASS | name={hf_data.get('name')} | token_role={auth_type}")
    else:
        print(f"  Whoami -> HTTP {code} | {str(hf_data)[:200]}")

    print("\n=== 4. WHITECIRCLE ===")
    wc_key = env.get("WHITECIRCLE_API_KEY", "")
    wc_env = env.get("WHITECIRCLE_ENVIRONMENT_ID", "")
    wc_region = env.get("WHITECIRCLE_REGION", "us")
    wc_env_valid = bool(wc_env and "your_" not in wc_env and not wc_env.endswith("_here"))
    print(f"  Region={wc_region} | env_id_set={wc_env_valid}")
    try:
        from whitecircle import Event, WhiteCircle

        kwargs = {"api_key": wc_key, "region": wc_region}
        if wc_env_valid:
            kwargs["environment_id"] = wc_env
        wc = WhiteCircle(**kwargs)
        try:
            usage = wc.billing.usage()
            print(f"  billing.usage() -> PASS | {str(usage)[:320]}")
        except Exception as exc:
            print(f"  billing.usage() -> {type(exc).__name__}: {exc}")
        try:
            policies = wc.policies.list()
            print(f"  policies.list() -> PASS | {str(policies)[:320]}")
        except Exception as exc:
            print(f"  policies.list() -> {type(exc).__name__}: {exc}")
        try:
            conds = wc.conditions.list()
            print(f"  conditions.list() -> PASS | {str(conds)[:320]}")
        except Exception as exc:
            print(f"  conditions.list() -> {type(exc).__name__}: {exc}")
        try:
            res = wc.events.check(
                Event.assistant("Added authorization check: if account.owner_id != user.id: raise PermissionError()"),
                external_session_id="open-glasswing-check",
            )
            print(
                f"  events.check() -> PASS | checked={getattr(res, 'checked', None)} | "
                f"flagged={getattr(res, 'flagged', None)} | note={getattr(res, 'note', '')!r}"
            )
        except Exception as exc:
            print(f"  events.check() -> {type(exc).__name__}: {exc}")
    except Exception as exc:
        print(f"  WhiteCircle SDK error: {exc}")

    print("\n=== 5. MODAL ===")
    try:
        import modal

        modal_bin = str(root / ".venv" / "bin" / "modal")
        for args in (
            [modal_bin, "profile", "current"],
            [modal_bin, "billing", "summary"],
        ):
            proc = subprocess.run(args, capture_output=True, text=True, timeout=25)
            out = (proc.stdout or proc.stderr).strip().replace("\n", " | ")
            print(f"  {' '.join(args[1:])} -> rc={proc.returncode} | {out[:300]}")

        app = modal.App.lookup(env.get("MODAL_APP_NAME", "open-glasswing-verifier"), create_if_missing=True)
        sb = modal.Sandbox.create(app=app, timeout=30)
        try:
            proc = sb.exec("python3", "-c", "print('modal-sandbox-ok')", timeout=15)
            out = proc.stdout.read().strip()
            rc = proc.wait()
            print(f"  Sandbox -> {'PASS' if rc == 0 else 'FAIL'} (rc={rc}) | output={out!r}")
        finally:
            sb.terminate()
    except Exception as exc:
        print(f"  Modal -> ERROR: {exc}")

    print("\n=== 6. TINKER (RESERVED) ===")
    tk = env.get("TINKER_API_KEY", "")
    print(f"  TINKER_API_KEY present={bool(tk)} (NOT spent in this sprint; saved for your next project)")


if __name__ == "__main__":
    main()
