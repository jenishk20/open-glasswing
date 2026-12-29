"""Detached Modal cloud orchestrator for $0 Fireworks Free Serverless GRPO on Inkling 2 Small.

Runs the lightweight CPU manager inside Modal's cloud (~$0.03-$0.05/hr, zero GPU cost) so training
continues 24/7 even when your laptop sleeps or lid closes. All winning trajectories, metrics, and
result.json persist on the Modal Volume `open-glasswing-runs`.

Launch detached:
    modal run --detach scripts/modal_train_grpo.py
"""

from __future__ import annotations

import os
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parents[1]

ENV_KEYS_TO_FORWARD = (
    "FIREWORKS_API_KEY",
    "FIREWORKS_ACCOUNT_ID",
    "FIREWORKS_BASE_MODEL",
    "FIREWORKS_TRAINING_TIER",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "MODAL_APP_NAME",
    "WHITECIRCLE_API_KEY",
    "WHITECIRCLE_ENVIRONMENT_ID",
    "WHITECIRCLE_REGION",
    "WHITECIRCLE_ENABLED",
    "GITHUB_TOKEN",
    "HF_TOKEN",
)


def _load_local_env_secret() -> dict[str, str]:
    """Read local .env ONLY at launch time (never baked into the container image)."""
    env_file = ROOT / ".env"
    values: dict[str, str] = {"WANDB_MODE": "disabled", "PYTHONUNBUFFERED": "1"}
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k in ENV_KEYS_TO_FORWARD and v and "your_" not in v and not v.endswith("_here"):
                values[k] = v
    for k in ENV_KEYS_TO_FORWARD:
        if k not in values and os.environ.get(k):
            values[k] = os.environ[k]
    return values


app = modal.App("open-glasswing-grpo-orchestrator")
runs_vol = modal.Volume.from_name("open-glasswing-runs", create_if_missing=True)

orchestrator_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "fireworks-ai[training]>=1.2.46",
        "modal>=0.73.0",
        "whitecircle>=0.2.0",
        "datasets>=3.0.0",
        "huggingface-hub>=0.26.0",
        "httpx>=0.27.0",
        "pydantic>=2.9.0",
        "pydantic-settings>=2.6.0",
        "python-dotenv>=1.0.1",
        "pyyaml>=6.0.2",
        "rich>=13.9.0",
        "typer>=0.12.5",
        "openai>=1.55.0",
        "pillow>=12.0.0",
        "hydra-core>=1.3.6",
        "wandb>=0.28.2",
    )
    .env({"PYTHONPATH": "/app", "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled"})
    .add_local_dir(str(ROOT / "src" / "open_glasswing"), remote_path="/app/open_glasswing")
    .add_local_dir(str(ROOT / "third_party" / "cookbook" / "training"), remote_path="/app/training")
    .add_local_file(str(ROOT / "configs" / "rl_inkling_free.yaml"), remote_path="/app/configs/rl_inkling_free.yaml")
    .add_local_file(str(ROOT / "data" / "train_verified.jsonl"), remote_path="/app/data/train_verified.jsonl")
)


@app.function(
    image=orchestrator_image,
    cpu=2.0,
    memory=4096,
    timeout=43200,  # 12 hours max
    volumes={"/vol/runs": runs_vol},
    secrets=[modal.Secret.from_dict(_load_local_env_secret())],
)
def run_grpo_cloud() -> dict:
    import shutil
    import yaml
    from open_glasswing.rl.train_fireworks_grpo import launch_fireworks_grpo

    os.chdir("/app")

    # Point logs and winning trajectories into the persistent Modal Volume
    cfg_path = Path("/app/configs/rl_inkling_free.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["log_path"] = "/vol/runs/fireworks_grpo_cloud_v1"
    cfg["trajectory_log_path"] = "/vol/runs/winning_trajectories.jsonl"
    cloud_cfg_path = Path("/tmp/rl_inkling_cloud.yaml")
    cloud_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    Path(cfg["log_path"]).mkdir(parents=True, exist_ok=True)
    print("=== Open-Glasswing Detached Cloud GRPO Orchestrator Starting ===", flush=True)
    print(f"Persistent volume mounted at /vol/runs | config={cloud_cfg_path}", flush=True)

    import threading

    stop_evt = threading.Event()

    def _periodic_commit() -> None:
        while not stop_evt.wait(180.0):
            try:
                runs_vol.commit()
            except Exception as exc:
                print(f"[Volume commit warning] {exc}", flush=True)

    committer = threading.Thread(target=_periodic_commit, daemon=True)
    committer.start()

    try:
        result = launch_fireworks_grpo(cloud_cfg_path)
        return result
    finally:
        stop_evt.set()
        runs_vol.commit()
        print("Committed /vol/runs to Modal Volume 'open-glasswing-runs'.", flush=True)


@app.local_entrypoint()
def main() -> None:
    print("Submitting Open-Glasswing GRPO orchestrator to Modal cloud (detached-ready)...")
    result = run_grpo_cloud.remote()
    print("Cloud GRPO finished:", result)
