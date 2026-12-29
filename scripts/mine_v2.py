"""Mine 360 brand-new pre-2025 Python/JS/Go CVE candidates excluding prior candidates and PatchEval."""

from __future__ import annotations

from pathlib import Path
from open_glasswing.config import get_settings
from open_glasswing.data.osv_miner import (
    load_instances_jsonl,
    mine_github_advisories,
    save_instances_jsonl,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    settings = get_settings()
    existing_ids: set[str] = set()
    for p in (ROOT / "data" / "train_candidates.jsonl", ROOT / "data" / "train_verified.jsonl"):
        if p.exists():
            for inst in load_instances_jsonl(p):
                existing_ids.add(inst.instance_id)

    out_path = ROOT / "data" / "train_candidates_v2.jsonl"
    print(f"Excluding {len(existing_ids)} previously mined candidate IDs. Writing new candidates to {out_path}...", flush=True)
    items = mine_github_advisories(
        split="train",
        max_items=360,
        github_token=settings.github_token,
        hf_token=settings.hf_token,
        max_per_repo=3,
        exclude_instance_ids=existing_ids,
        output_path=out_path,
    )
    save_instances_jsonl(items, out_path)
    print(f"DONE: Saved {len(items)} brand-new pre-2025 candidates to {out_path}", flush=True)


if __name__ == "__main__":
    main()
