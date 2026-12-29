"""Promote any Fireworks Serverless RL checkpoint to Custom Models (Ready for SMI).

Usage:
    python scripts/promote_checkpoint.py --session ts-6e689c9efd0d4cd1953260cc69864aca --output-id open-glasswing-step20
"""

from __future__ import annotations

import argparse
from fireworks.training.sdk import FireworksClient
from open_glasswing.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote a Fireworks serverless RL checkpoint to Custom Models.")
    parser.add_argument("--session", required=True, help="Training session ID (e.g. ts-6e689c9efd0d4cd1953260cc69864aca).")
    parser.add_argument("--checkpoint", default="", help="Optional substring to match checkpoint name (defaults to latest promotable).")
    parser.add_argument("--output-id", required=True, help="Target Custom Model ID (e.g. open-glasswing-step20).")
    parser.add_argument("--base-model", default="accounts/fireworks/models/inkling-2-small")
    parser.add_argument("--deploy-smi", action="store_true", help="Also deploy the promoted LoRA to Serverless SMI ($0 idle).")
    args = parser.parse_args()

    s = get_settings()
    fw = FireworksClient(api_key=s.fireworks_api_key)
    session_res = f"accounts/{s.fireworks_account_id}/trainingSessions/{args.session}"
    ckpts = fw.list_training_session_checkpoints(session_res)
    promotable = [c for c in ckpts if c.get("promotable")]
    if not promotable:
        raise SystemExit(f"No promotable checkpoints found in {session_res}.")

    chosen = None
    if args.checkpoint:
        for c in promotable:
            if args.checkpoint in str(c.get("name", "")):
                chosen = c
                break
    else:
        chosen = promotable[0]

    if chosen is None:
        raise SystemExit(f"No promotable checkpoint matching '{args.checkpoint}'. Available: {[c.get('name') for c in promotable]}")

    print(f"Promoting {chosen['name']} -> accounts/{s.fireworks_account_id}/models/{args.output_id} ...")
    res = fw.promote_session_checkpoint(
        name=chosen["name"],
        output_model_id=args.output_id,
        base_model=args.base_model,
    )
    print("Promoted successfully:", res)
    if args.deploy_smi:
        import httpx

        r = httpx.post(
            f"https://api.fireworks.ai/v1/accounts/{s.fireworks_account_id}/deployedModels",
            headers={"Authorization": f"Bearer {s.fireworks_api_key}", "Content-Type": "application/json"},
            json={
                "model": f"accounts/{s.fireworks_account_id}/models/{args.output_id}",
                "displayName": args.output_id,
                "serverless": True,
            },
            timeout=30,
        )
        print("SMI Deploy:", r.status_code, r.text)
    else:
        print(f"Open Custom Models -> {args.output_id} -> Deploy -> Deploy to SMI ($0 idle, pay per token).")


if __name__ == "__main__":
    main()
