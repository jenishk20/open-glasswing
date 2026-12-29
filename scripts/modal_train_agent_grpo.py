"""True non-blocking detached Modal cloud launcher for Multi-Turn Agentic GRPO on Inkling 2 Small.

Uses `.spawn()` inside `modal run --detach` so the local CLI submits the cloud job, prints the
Modal dashboard URL + Function Call ID, and exits cleanly — impossible to accidentally cancel
from a laptop disconnect or sleep.

Launch:
    modal run --detach scripts/modal_train_agent_grpo.py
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
    env_file = ROOT / ".env"
    values: dict[str, str] = {"WANDB_MODE": "disabled", "PYTHONUNBUFFERED": "1"}
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k in ENV_KEYS_TO_FORWARD and v and "your_" not in v and not v.endswith("_here"):
                values[k] = v
    for k in ENV_KEYS_TO_FORWARD:
        if k not in values and os.environ.get(k):
            values[k] = os.environ[k]
    return values


app = modal.App("open-glasswing-agent-grpo")
runs_vol = modal.Volume.from_name("open-glasswing-runs", create_if_missing=True)

agent_orchestrator_image = (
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
    .add_local_file(
        str(ROOT / "configs" / "rl_inkling_agent_free.yaml"),
        remote_path="/app/configs/rl_inkling_agent_free.yaml",
    )
    .add_local_file(
        str(ROOT / "data" / "train_verified.jsonl"),
        remote_path="/app/data/train_verified.jsonl",
    )
)


@app.function(
    image=agent_orchestrator_image,
    cpu=2.0,
    memory=4096,
    timeout=43200,  # 12 hours max
    volumes={"/vol/runs": runs_vol},
    secrets=[modal.Secret.from_dict(_load_local_env_secret())],
)
def run_agent_grpo_cloud() -> dict:
    import threading
    import yaml
    from open_glasswing.rl.train_fireworks_grpo import launch_fireworks_grpo

    os.chdir("/app")

    cfg_path = Path("/app/configs/rl_inkling_agent_free.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["log_path"] = "/vol/runs/fireworks_agent_grpo_v1"
    cfg["trajectory_log_path"] = "/vol/runs/winning_agent_trajectories.jsonl"
    cloud_cfg_path = Path("/tmp/rl_inkling_agent_cloud.yaml")
    cloud_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    Path(cfg["log_path"]).mkdir(parents=True, exist_ok=True)
    print("=== Open-Glasswing MULTI-TURN AGENTIC GRPO Orchestrator Starting ===", flush=True)

    stop_evt = threading.Event()

    def _periodic_commit() -> None:
        while not stop_evt.wait(180.0):
            try:
                runs_vol.commit()
            except Exception as exc:
                print(f"[Volume commit warning] {exc}", flush=True)

    threading.Thread(target=_periodic_commit, daemon=True).start()

    try:
        return launch_fireworks_grpo(cloud_cfg_path)
    finally:
        stop_evt.set()
        runs_vol.commit()
        print("Committed /vol/runs to Modal Volume 'open-glasswing-runs'.", flush=True)


@app.local_entrypoint()
def main(wait: bool = False) -> None:
    if wait:
        print("Running Multi-Turn Agentic GRPO on Modal cloud (attached)...")
        res = run_agent_grpo_cloud.remote()
        print("Finished:", res)
    else:
        call = run_agent_grpo_cloud.spawn()
        print(f"Spawned detached Multi-Turn Agentic GRPO job! call_id={call.object_id}")
        print("You can close your terminal or laptop lid — training continues 24/7 in Modal cloud.")
