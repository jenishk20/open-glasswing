"""Retry any network/transient-error instances inside an existing agent eval JSON report."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from open_glasswing.config import get_settings
from open_glasswing.data.osv_miner import load_instances_jsonl
from open_glasswing.data.patcheval_loader import load_patcheval_instances
from open_glasswing.eval.run_agent_eval import _eval_one_agent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path, help="Path to existing eval JSON report.")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    cfg = get_settings()
    data = json.loads(args.report.read_text(encoding="utf-8"))
    results = data["results"]
    errored_ids = {r["instance_id"] for r in results if r.get("error")}
    if not errored_ids:
        print(f"No errored instances in {args.report}.")
        return

    suite = data["suite"]
    limit = data["total"]
    if suite in {"patcheval_hint", "patcheval_no_hint"}:
        instances = load_patcheval_instances(
            hf_token=cfg.hf_token,
            github_token=cfg.github_token,
            limit=limit,
            fetch_full_files=False,
        )
    elif suite == "fresh_2026":
        instances = load_instances_jsonl(Path("data/fresh_2026_verified.jsonl"))[:limit]
    else:
        raise ValueError(f"Unsupported suite: {suite}")

    to_retry = [inst for inst in instances if inst.instance_id in errored_ids]
    print(f"Retrying {len(to_retry)} errored instances in {args.report} ({data['model']} on {suite})...")

    new_by_id: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [
            pool.submit(
                _eval_one_agent,
                idx,
                len(to_retry),
                inst,
                no_hint=bool(data["no_hint"]),
                model=data["model"],
                provider="fireworks",
                base_url="",
                max_turns=int(data["max_turns"]),
                cfg=cfg,
            )
            for idx, inst in enumerate(to_retry, start=1)
        ]
        for fut in as_completed(futs):
            rec = fut.result()
            new_by_id[rec["instance_id"]] = rec

    merged = [new_by_id.get(r["instance_id"], r) for r in results]
    total = max(1, len(merged))
    passed = sum(1 for r in merged if r.get("passed_all"))
    applied = sum(1 for r in merged if r.get("patch_applied"))
    wc_flagged = sum(1 for r in merged if r.get("whitecircle_flagged"))
    remaining_err = sum(1 for r in merged if r.get("error"))

    data["results"] = merged
    data["verified_pass_rate"] = round(100.0 * passed / total, 2)
    data["patch_applied_rate"] = round(100.0 * applied / total, 2)
    data["whitecircle_flag_rate"] = round(100.0 * wc_flagged / total, 2)
    data["avg_turns"] = round(sum(r.get("turns", 0) for r in merged) / total, 2)
    data["avg_tool_calls"] = round(sum(r.get("tool_calls", 0) for r in merged) / total, 2)

    args.report.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(
        f"Updated {args.report}: pass={data['verified_pass_rate']}% ({passed}/{total}) | "
        f"applied={data['patch_applied_rate']}% | avg_turns={data['avg_turns']} | remaining_errors={remaining_err}"
    )


if __name__ == "__main__":
    main()
