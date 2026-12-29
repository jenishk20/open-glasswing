"""Launcher for Fireworks Free Serverless GRPO on Inkling 2 Small."""

from __future__ import annotations

import functools
import os
import sys
from pathlib import Path
from typing import Any
import yaml
from rich.console import Console
from open_glasswing.config import get_settings
from open_glasswing.data.osv_miner import load_instances_jsonl
from open_glasswing.rl.agent_rollout import make_agent_rollout_fn, prepare_agent_rl_rows
from open_glasswing.rl.rollout import make_cve_rollout_fn, prepare_rl_rows

console = Console()


def _ensure_cookbook_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    cookbook_root = repo_root / "third_party" / "cookbook"
    if cookbook_root.exists() and str(cookbook_root) not in sys.path:
        sys.path.insert(0, str(cookbook_root))


def launch_fireworks_grpo(config_path: Path) -> dict[str, Any]:
    """Load YAML config and start Fireworks serverless async GRPO (`--training-tier free`)."""
    settings = get_settings()
    if not settings.fireworks_api_key or "your_" in settings.fireworks_api_key:
        raise RuntimeError("FIREWORKS_API_KEY is not configured in .env.")

    # Export env vars for the Fireworks SDK / cookbook
    os.environ["FIREWORKS_API_KEY"] = settings.fireworks_api_key
    if settings.fireworks_account_id:
        os.environ["FIREWORKS_ACCOUNT_ID"] = settings.fireworks_account_id
    if settings.hf_token:
        os.environ.setdefault("HF_TOKEN", settings.hf_token)

    raw_cfg: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dataset_path = Path(raw_cfg["train_dataset_path"])
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Verified training dataset not found at {dataset_path}. "
            "Run `open-glasswing mine-osv` and `open-glasswing verify-dataset` first."
        )

    _ensure_cookbook_on_path()
    try:
        from training.recipes.experiment import async_rl_loop_serverless
        from training.recipes.experiment.async_rl_loop_serverless import Config
        from training.utils import WandBConfig
        from training.utils.data import compute_advantages
        from training.utils.rl.losses import has_reward_variance
    except ImportError as exc:
        raise RuntimeError(
            "Fireworks training cookbook is not installed yet.\n"
            "Run: bash scripts/setup_fireworks_cookbook.sh"
        ) from exc

    instances = load_instances_jsonl(dataset_path)
    max_rows = int(raw_cfg.get("max_rows", len(instances)))
    mode = str(raw_cfg.get("mode", "single_turn"))
    no_hint_prob = float(raw_cfg.get("no_hint_probability", 0.50))

    if mode == "agent":
        rows = prepare_agent_rl_rows(instances[:max_rows], no_hint_probability=no_hint_prob)
    else:
        rows = prepare_rl_rows(instances[:max_rows], no_hint_probability=no_hint_prob)
    if not rows:
        raise RuntimeError(f"No training rows loaded from {dataset_path}.")

    log_dir = Path(str(raw_cfg.get("log_path", "runs/fireworks_grpo_logs")))
    log_dir.mkdir(parents=True, exist_ok=True)

    base_model = str(raw_cfg.get("base_model", settings.fireworks_base_model))
    tokenizer_model = str(raw_cfg.get("tokenizer_model", "thinkingmachines/Inkling-2-Small"))
    renderer_name = str(raw_cfg.get("renderer_name", "inkling2"))
    training_tier = str(raw_cfg.get("training_tier", settings.fireworks_training_tier))

    # Disable W&B interactive prompts unless WANDB_API_KEY is explicitly configured
    if not os.environ.get("WANDB_API_KEY"):
        os.environ.setdefault("WANDB_MODE", "disabled")
        wandb_cfg = WandBConfig(project=None)
    else:
        wandb_cfg = WandBConfig(project=str(raw_cfg.get("experiment_name", "open-glasswing-grpo")))

    rl_cfg = Config(
        base_model=base_model,
        tokenizer_model=tokenizer_model,
        dataset=str(dataset_path),
        learning_rate=float(raw_cfg.get("learning_rate", 1.5e-5)),
        completions_per_prompt=int(raw_cfg.get("completions_per_prompt", 4)),
        prompt_groups_per_step=int(raw_cfg.get("prompt_groups_per_step", 4)),
        min_group_size=int(raw_cfg.get("min_group_size", 2)),
        max_completion_tokens=int(raw_cfg.get("max_completion_tokens", 6144)),
        max_seq_len=int(raw_cfg.get("max_seq_len", 32768)),
        temperature=float(raw_cfg.get("temperature", 0.8)),
        epochs=int(raw_cfg.get("epochs", 3)),
        shuffle=False,
        max_rows=len(rows),
        lora_rank=int(raw_cfg.get("lora_rank", 16)),
        lora_alpha=int(raw_cfg.get("lora_alpha", 32)),
        max_concurrency_rollout_sample=int(raw_cfg.get("max_concurrency_rollout_sample", 16)),
        sample_timeout=float(raw_cfg.get("sample_timeout", 1800.0)),
        dcp_save_interval=int(raw_cfg.get("dcp_save_interval", 2)),
        snapshot_prefix=str(raw_cfg.get("snapshot_prefix", "oglasswing")),
        init_from_checkpoint=raw_cfg.get("init_from_checkpoint") or None,
        log_path=str(log_dir),
        metrics_file=str(log_dir / "metrics.jsonl"),
        training_tier=training_tier,
        wandb=wandb_cfg,
    )

    reasoning_effort = raw_cfg.get("reasoning_effort", 0.35 if mode == "agent" else 0.4)
    if mode == "agent":
        rollout_factory = functools.partial(
            make_agent_rollout_fn,
            renderer_name=renderer_name,
            reasoning_effort=float(reasoning_effort) if reasoning_effort is not None else None,
            max_turns=int(raw_cfg.get("max_turns", 6)),
            max_prompt_tokens=int(raw_cfg.get("max_prompt_tokens", 28_000)),
            modal_timeout_seconds=int(raw_cfg.get("modal_timeout_seconds", 360)),
            use_whitecircle_gate=bool(raw_cfg.get("use_whitecircle_gate", True)),
            trajectory_log_path=str(raw_cfg.get("trajectory_log_path", "runs/winning_agent_trajectories.jsonl")),
            model_id=base_model,
            settings=settings,
        )
    else:
        rollout_factory = functools.partial(
            make_cve_rollout_fn,
            renderer_name=renderer_name,
            reasoning_effort=float(reasoning_effort) if reasoning_effort is not None else None,
            modal_timeout_seconds=int(raw_cfg.get("modal_timeout_seconds", 90)),
            use_whitecircle_gate=bool(raw_cfg.get("use_whitecircle_gate", True)),
            trajectory_log_path=str(raw_cfg.get("trajectory_log_path", "runs/winning_trajectories.jsonl")),
            model_id=base_model,
            settings=settings,
        )

    import json
    import logging
    from training.utils.progress import TerminalProgress, progress_stop

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    console.print(
        f"[bold green]Launching Fireworks Serverless GRPO[/bold green]\n"
        f"  base_model:      [cyan]{base_model}[/cyan]\n"
        f"  tokenizer_model: [cyan]{tokenizer_model}[/cyan] (renderer={renderer_name})\n"
        f"  training_tier:   [cyan]{training_tier}[/cyan]\n"
        f"  lora_rank:       [cyan]{rl_cfg.lora_rank}[/cyan] (<=64: Deploy to SMI compatible!)\n"
        f"  train_rows:      [cyan]{len(rows)}[/cyan] x {rl_cfg.epochs} epochs"
    )

    with TerminalProgress(
        run_dir=log_dir,
        title=f"Open-Glasswing GRPO · {rl_cfg.snapshot_prefix}",
        open_page=False,
    ) as progress:
        progress("run_started", method="rl", base_model=base_model, run_id=rl_cfg.snapshot_prefix)
        try:
            result = async_rl_loop_serverless.main(
                rl_cfg,
                rollout_fn_factory=rollout_factory,
                advantage_fn=compute_advantages,
                dynamic_filter_fn=has_reward_variance,
                rows=rows,
                progress_fn=progress,
            )
        except BaseException as exc:
            progress_stop(progress, exc)
            raise

    (log_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    console.print(f"[bold green]GRPO Run Complete! Saved result.json to {log_dir / 'result.json'}[/bold green]")
    return result
