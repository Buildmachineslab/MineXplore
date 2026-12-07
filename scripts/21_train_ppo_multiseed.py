#!/usr/bin/env python3
"""Train PPO on the mining environment with multiple seeds and aggregate mean±std statistics.

Key termination criteria (per seed):
  1. Rolling mean coverage >= --target-coverage (default 0.90)  → success stop
  2. Rolling mean coverage drops > --coverage-drop-threshold (default 0.05) from best  → early stop
  3. Max timesteps / episodes reached  → budget stop

Output layout:
  outputs/rllib_runs/ppo_{YYYYMMDD_HHMMSS}_{N}seeds/
    seed_{S}/
      plots/                   (per-seed plots, same style as 20_train_rllib_ppo.py)
      checkpoints/
      training_history.csv
      training_history.jsonl
      training_summary.json
    aggregate_plots/
      reward_multiseed.png     (mean±std across seeds)
      coverage_multiseed.png
      collision_rate_multiseed.png
      new_cells_multiseed.png
    multiseed_summary.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib
# Always use a headless backend to avoid Tkinter thread crashes under Ray workers.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _ensure_space_safe_python() -> None:
    """Re-exec via a no-space interpreter path so Ray worker launch is stable."""
    if " " not in sys.executable:
        return
    if os.environ.get("MINING_ENV_SAFE_PYTHON_REEXEC") == "1":
        return

    venv_prefix = Path(sys.prefix)
    safe_link = Path(f"/tmp/mining_env_venv_{os.getuid()}")

    try:
        if safe_link.is_symlink():
            link_target = Path(os.readlink(safe_link))
            if not link_target.is_absolute():
                link_target = (safe_link.parent / link_target).resolve()
            if link_target != venv_prefix:
                safe_link.unlink()
        elif safe_link.exists():
            safe_link = Path(f"/tmp/mining_env_venv_{os.getuid()}_{os.getpid()}")

        if not safe_link.exists():
            safe_link.symlink_to(venv_prefix, target_is_directory=True)
    except OSError as exc:
        raise RuntimeError(
            f"Failed to create space-safe interpreter link: {safe_link} -> {venv_prefix}"
        ) from exc

    safe_python = safe_link / "bin" / "python"
    if not safe_python.exists():
        raise FileNotFoundError(f"Space-safe python executable not found: {safe_python}")

    env = os.environ.copy()
    env["MINING_ENV_SAFE_PYTHON_REEXEC"] = "1"
    os.execve(str(safe_python), [str(safe_python), *sys.argv], env)


_ensure_space_safe_python()

import ray
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mining_env.config import EnvConfig
from mining_env.single_agent_env import SingleAgentMiningEnv


# ---------------------------------------------------------------------------
# Mode presets (same as 20_train_rllib_ppo.py)
# ---------------------------------------------------------------------------

MODE_PRESETS = {
    "rapid": {
        "max_steps": 300,
        "total_timesteps": 300_000,
        "train_batch_size": 2048,
        "sgd_minibatch_size": 512,
        "num_workers": 2,
    },
    "full": {
        "max_steps": 6000,
        "total_timesteps": 120_000_000,
        "train_batch_size": 6000,
        "sgd_minibatch_size": 512,
        "num_workers": 2,
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_ray_runtime_env(worker_blas_threads: int) -> dict[str, Any]:
    threads = str(max(1, int(worker_blas_threads)))
    # Use PYTHONPATH instead of py_modules — py_modules causes Ray to re-package and
    # re-execute the venv python via a shell command, which splits paths with spaces.
    existing_pypath = os.environ.get("PYTHONPATH", "")
    new_pypath = str(REPO_ROOT) + (":" + existing_pypath if existing_pypath else "")
    return {
        "env_vars": {
            "OMP_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
            "MPLBACKEND": "Agg",
            "PYTHONPATH": new_pypath,
        },
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _rolling_mean(values: list[float], window: int) -> list[float]:
    out: list[float] = []
    if not values:
        return out
    q: deque[float] = deque()
    running = 0.0
    for v in values:
        q.append(v)
        running += v
        if len(q) > window:
            running -= q.popleft()
        out.append(running / len(q))
    return out


def _fmt_float(value: float, decimals: int = 3) -> str:
    if not math.isfinite(value):
        return "nan"
    return f"{value:.{decimals}f}"


def _safe_weighted_mean(weighted_sum: float, count: int) -> float:
    return float(weighted_sum / count) if count > 0 else float("nan")


def _normalize_coverage(raw_coverage: float, effective_map_fraction: float) -> float:
    """Map raw coverage to normalized coverage where effective_map_fraction => 100%."""
    if not math.isfinite(raw_coverage):
        return float("nan")
    denom = max(float(effective_map_fraction), 1e-9)
    normalized = raw_coverage / denom
    return float(min(max(normalized, 0.0), 1.0))


def _flatten_for_csv(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            _flatten_for_csv(key, v, out)
        return
    if isinstance(value, (list, tuple)):
        out[prefix] = json.dumps(value)
        return
    out[prefix] = value


def _choose_ray_temp_dir(user_path: str | None) -> Path:
    """Pick a writable Ray temp dir with safe UNIX socket path length."""
    if user_path is not None:
        candidates = [Path(user_path)]
    else:
        candidates = [
            Path.home() / "raytmp",
            Path("/tmp/ray"),
        ]

    errors: list[str] = []
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            resolved.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            errors.append(f"{candidate}: mkdir failed ({exc})")
            continue

        socket_probe = (
            resolved
            / "session_20260417_000000_000000_000000"
            / "sockets"
            / "plasma_store"
        )
        if len(str(socket_probe)) > 107:
            errors.append(
                f"{resolved}: unix socket path too long ({len(str(socket_probe))} > 107)"
            )
            continue

        return resolved

    raise RuntimeError(
        "Unable to find a usable Ray temp dir. Tried: " + "; ".join(errors)
    )


# ---------------------------------------------------------------------------
# RLlib callbacks
# ---------------------------------------------------------------------------

class MiningPPOCallbacks(DefaultCallbacks):
    """Emit episode-end exploration diagnostics as RLlib custom metrics."""

    def on_episode_end(self, *, episode, **kwargs):
        info: dict[str, Any] | None = None
        for agent_id in ("agent_0", "agent0"):
            try:
                cand = episode.last_info_for(agent_id)
            except Exception:
                cand = None
            if isinstance(cand, dict):
                info = cand
                break

        if info is None:
            try:
                cand = episode.last_info_for()
            except Exception:
                cand = None
            if isinstance(cand, dict):
                info = cand

        if info is None:
            return

        episode_info = info.get("episode", {}) if isinstance(info.get("episode"), dict) else {}
        new_cells_total = float(episode_info.get("new_cells_total", info.get("new_cells_seen", 0.0)))
        collision_steps = float(episode_info.get("collision_steps", info.get("collision_steps", 0.0)))
        step_budget = float(episode_info.get("max_steps_budget", 1.0))
        episode_steps = float(episode_info.get("steps", 0.0))
        budget_utilization = episode_steps / max(step_budget, 1.0)

        episode.custom_metrics["coverage_fraction"] = float(info.get("coverage_fraction", 0.0))
        episode.custom_metrics["collision_rate"] = float(
            bool(info.get("collision_terminated", False) or info.get("collision", False))
        )
        episode.custom_metrics["new_cells_total"] = new_cells_total
        episode.custom_metrics["collision_steps"] = collision_steps
        episode.custom_metrics["budget_utilization"] = budget_utilization
        episode.custom_metrics["milestone_05_rate"] = float(bool(info.get("milestone_05_reached", False)))
        episode.custom_metrics["milestone_10_rate"] = float(bool(info.get("milestone_10_reached", False)))
        episode.custom_metrics["milestone_25_rate"] = float(bool(info.get("milestone_25_reached", False)))
        episode.custom_metrics["milestone_75_rate"] = float(bool(info.get("milestone_75_reached", False)))
        episode.custom_metrics["minimap_mean"] = float(info.get("minimap_mean", 0.0))
        episode.custom_metrics["frontier_alignment"] = float(info.get("frontier_alignment", 0.0))


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train RLlib PPO on the mining env with multiple random seeds"
    )

    # --- multi-seed settings ---
    parser.add_argument(
        "--num-seeds", type=int, default=5,
        help="Number of independent seeds to run (default: 5)",
    )
    parser.add_argument(
        "--seeds", type=str, default=None,
        help="Comma-separated list of integer seeds. "
             "If omitted, paper seeds 42,142,242,342,442 are used.",
    )
    parser.add_argument(
        "--coverage-drop-threshold", type=float, default=0.05,
        help="Early-stop a seed if rolling-mean coverage drops more than this "
             "amount below its best-seen value (default: 0.05 = 5%%).",
    )
    parser.add_argument(
        "--effective-map-fraction", type=float, default=1.0,
        help=(
            "Coverage normalization factor. 1.0 means full map. "
            "0.5 means 50%% raw map coverage is shown as 100%% normalized coverage."
        ),
    )

    # --- mode / budget ---
    parser.add_argument("--mode", type=str, default="full", choices=["rapid", "full"])
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--total-episodes", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)

    # --- env ---
    parser.add_argument("--spawn-mode", type=str, default="region_a")
    parser.add_argument(
        "--xml-path", type=str,
        default="mining_env/mining_information_xml/chilean_mine_geometry.xml",
    )
    parser.add_argument(
        "--tunnel-polygon-pkl", type=str,
        default="mining_env/mining_information_xml/meshes/tunnel_polygon.pkl",
    )
    parser.add_argument("--lidar-beams", type=int, default=16)
    parser.add_argument("--lidar-max-range", type=float, default=10.0)
    parser.add_argument("--lidar-noise", type=float, default=0.01)
    parser.add_argument("--lidar-dropout", type=float, default=0.0)
    parser.add_argument("--physics-dt", type=float, default=0.005)
    parser.add_argument("--control-dt", type=float, default=0.1)

    # --- compute ---
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--num-envs-per-worker", type=int, default=1)
    parser.add_argument("--num-gpus", type=int, default=0)
    parser.add_argument("--torch-num-threads", type=int, default=4)
    parser.add_argument("--worker-blas-threads", type=int, default=1)

    # --- model ---
    parser.add_argument("--policy-model", type=str, default="lstm", choices=["mlp", "lstm"])
    parser.add_argument("--lstm-cell-size", type=int, default=256)
    parser.add_argument("--max-seq-len", type=int, default=20)

    # --- training hyperparams ---
    parser.add_argument("--train-batch-size", type=int, default=None)
    parser.add_argument("--sgd-minibatch-size", type=int, default=None)
    parser.add_argument("--num-sgd-iter", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.97)
    parser.add_argument("--entropy-coeff", type=float, default=0.01)

    # --- logging / checkpointing ---
    parser.add_argument("--checkpoint-every-iters", type=int, default=10)
    parser.add_argument(
        "--print-every-episodes", "--print-every-iters",
        dest="print_every_iters", type=int, default=10,
    )
    parser.add_argument(
        "--plot-every-episodes", "--plot-every-iters",
        dest="plot_every_iters", type=int, default=5000,
    )
    parser.add_argument("--summary-window", type=int, default=100)
    parser.add_argument(
        "--block-summary-episodes", "--block-summary-iters",
        dest="block_summary_iters", type=int, default=100,
    )

    # --- termination ---
    # Default raised to 0.90 (was 0.80) — stop when rolling mean coverage >= 90%
    parser.add_argument(
        "--target-coverage", type=float, default=0.90,
        help="Stop training when rolling-mean coverage >= this value (default: 0.90).",
    )
    parser.add_argument("--target-coverage-window", type=int, default=100)

    # --- adaptive max-steps ---
    parser.add_argument("--adaptive-max-steps", action="store_true")
    parser.add_argument("--adaptive-max-steps-threshold", type=float, default=0.95)
    parser.add_argument("--adaptive-max-steps-scale", type=float, default=1.20)
    parser.add_argument("--adaptive-max-steps-ceiling", type=int, default=40000)
    parser.add_argument("--adaptive-max-steps-min-episodes", type=int, default=50)
    parser.add_argument("--adaptive-max-steps-cooldown-iters", type=int, default=5)

    # --- directories ---
    parser.add_argument("--run-dir", type=str, default="outputs/rllib_runs")
    parser.add_argument("--ray-temp-dir", type=str, default=None)

    return parser.parse_args()


def _resolve_seeds(args: argparse.Namespace) -> list[int]:
    """Return the list of seeds to use."""
    if args.seeds is not None:
        try:
            return [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        except ValueError as exc:
            raise ValueError(f"--seeds must be comma-separated integers: {exc}") from exc
    # Default paper seeds: 42, 142, 242, 342, 442, ...
    return [42 + i * 100 for i in range(args.num_seeds)]


def apply_mode_defaults(args: argparse.Namespace) -> argparse.Namespace:
    preset = MODE_PRESETS[args.mode]

    if args.max_steps is None:
        args.max_steps = int(preset["max_steps"])

    if args.adaptive_max_steps_threshold <= 0.0 or args.adaptive_max_steps_threshold > 1.0:
        raise ValueError("--adaptive-max-steps-threshold must be in (0, 1]")
    if args.adaptive_max_steps_scale <= 1.0:
        raise ValueError("--adaptive-max-steps-scale must be > 1.0")
    if args.adaptive_max_steps_ceiling < int(args.max_steps):
        raise ValueError("--adaptive-max-steps-ceiling must be >= --max-steps")

    disable_timestep_stop = args.total_timesteps is not None and int(args.total_timesteps) <= 0
    if disable_timestep_stop and args.total_episodes is None:
        raise ValueError("--total-timesteps <= 0 disables timestep stop; set --total-episodes")
    if disable_timestep_stop:
        args.total_timesteps = None
    elif args.total_timesteps is None and args.total_episodes is None:
        args.total_timesteps = int(preset["total_timesteps"])

    if args.train_batch_size is None:
        args.train_batch_size = int(preset["train_batch_size"])
    if args.sgd_minibatch_size is None:
        args.sgd_minibatch_size = int(preset["sgd_minibatch_size"])
    if args.num_workers is None:
        args.num_workers = int(preset["num_workers"])

    if args.target_coverage <= 0.0 or args.target_coverage > 1.0:
        raise ValueError("--target-coverage must be in (0, 1]")
    if args.target_coverage_window < 10:
        raise ValueError("--target-coverage-window must be >= 10")
    if not (0.0 < args.coverage_drop_threshold <= 1.0):
        raise ValueError("--coverage-drop-threshold must be in (0, 1]")
    if not (0.0 < args.effective_map_fraction <= 1.0):
        raise ValueError("--effective-map-fraction must be in (0, 1]")

    return args


def env_config_from_args(args: argparse.Namespace, seed: int) -> dict:
    return {
        "xml_path": args.xml_path,
        "tunnel_polygon_pkl": args.tunnel_polygon_pkl,
        "max_steps": int(args.max_steps),
        "spawn_mode": args.spawn_mode,
        "lidar_beams": int(args.lidar_beams),
        "lidar_max_range_m": float(args.lidar_max_range),
        "lidar_noise_sigma_m": float(args.lidar_noise),
        "lidar_dropout_prob": float(args.lidar_dropout),
        "physics_dt_s": float(args.physics_dt),
        "control_dt_s": float(args.control_dt),
        "seed": int(seed),
    }


def build_env_config(cfg_dict: dict) -> EnvConfig:
    cfg = EnvConfig(num_agents=1, max_steps=int(cfg_dict.get("max_steps", 6000)))

    def _resolve(path_like: str | Path) -> Path:
        path = Path(path_like)
        if not path.is_absolute():
            path = REPO_ROOT / path
        return path

    cfg.xml_path = _resolve(cfg_dict.get("xml_path", cfg.xml_path))
    cfg.tunnel_polygon_pkl = _resolve(cfg_dict.get("tunnel_polygon_pkl", cfg.tunnel_polygon_pkl))
    cfg.physics_dt_s = float(cfg_dict.get("physics_dt_s", cfg.physics_dt_s))
    cfg.control_dt_s = float(cfg_dict.get("control_dt_s", cfg.control_dt_s))
    cfg.spawn = replace(cfg.spawn, spawn_mode=str(cfg_dict.get("spawn_mode", cfg.spawn.spawn_mode)))
    cfg.lidar = replace(
        cfg.lidar,
        n_beams=int(cfg_dict.get("lidar_beams", cfg.lidar.n_beams)),
        max_range_m=float(cfg_dict.get("lidar_max_range_m", cfg.lidar.max_range_m)),
        noise_sigma_m=float(cfg_dict.get("lidar_noise_sigma_m", cfg.lidar.noise_sigma_m)),
        dropout_prob_per_scan=float(cfg_dict.get("lidar_dropout_prob", cfg.lidar.dropout_prob_per_scan)),
    )
    return cfg


def env_creator(env_config: dict):
    cfg = build_env_config(env_config)
    env = SingleAgentMiningEnv(cfg)
    seed = env_config.get("seed", None)
    if seed is not None:
        env.parallel_env._rng = np.random.default_rng(int(seed))
    return env


def _set_algo_max_steps(algo: Any, new_max_steps: int) -> None:
    def _apply_to_env(env: Any) -> None:
        if hasattr(env, "set_max_steps"):
            env.set_max_steps(new_max_steps)
            return
        target = getattr(env, "parallel_env", None)
        if target is not None and hasattr(target, "set_max_steps"):
            target.set_max_steps(new_max_steps)
            return
        cfg = getattr(env, "config", None)
        if cfg is not None and hasattr(cfg, "max_steps"):
            cfg.max_steps = max(1, int(new_max_steps))
    algo.workers.foreach_worker(lambda w: w.foreach_env(_apply_to_env))


# ---------------------------------------------------------------------------
# Per-seed summary boxes (console printing)
# ---------------------------------------------------------------------------

def _summary_box(title, episode, coverage_now, collision_rate_now, sec_per_episode_now) -> str:
    coverage_now_pct = 100.0 * coverage_now if math.isfinite(coverage_now) else float("nan")
    lines = [
        title,
        f"episode                  : {episode}",
        f"coverage_percentage      : {_fmt_float(coverage_now_pct, 2)}%",
        f"collision_rate_mean      : {_fmt_float(collision_rate_now, 3)}",
        f"seconds_per_episode      : {_fmt_float(sec_per_episode_now, 3)}",
    ]
    width = max(len(line) for line in lines) + 2
    top = "+" + "-" * width + "+"
    body = ["| " + line.ljust(width - 1) + "|" for line in lines]
    return "\n".join([top, *body, top])


def _block_summary_box(block_start_episode, block_end_episode,
                       avg_coverage, avg_collision_rate, avg_sec_per_episode) -> str:
    avg_coverage_pct = 100.0 * avg_coverage if math.isfinite(avg_coverage) else float("nan")
    episode_span = (
        f"{block_start_episode}-{block_end_episode}"
        if block_end_episode >= block_start_episode else "none"
    )
    lines = [
        "Episode Block Summary",
        f"episode_range             : {episode_span}",
        f"coverage_percentage       : {_fmt_float(avg_coverage_pct, 2)}%",
        f"collision_rate_mean       : {avg_collision_rate:.3f}",
        f"seconds_per_episode_mean  : {_fmt_float(avg_sec_per_episode, 3)}",
    ]
    width = max(len(line) for line in lines) + 2
    top = "+" + "-" * width + "+"
    body = ["| " + line.ljust(width - 1) + "|" for line in lines]
    return "\n".join([top, *body, top])


# ---------------------------------------------------------------------------
# Per-seed plots (same style as 20_train_rllib_ppo.py)
# ---------------------------------------------------------------------------

def _save_training_plots(history: list[dict], plot_dir: Path, summary_text: str) -> None:
    if not history:
        return
    plot_dir.mkdir(parents=True, exist_ok=True)

    episodes = [float(row["episodes_total"]) for row in history]
    reward_mean = [float(row["episode_reward_mean"]) for row in history]
    len_mean = [float(row["episode_len_mean"]) for row in history]

    fig, ax = plt.subplots(1, 1, figsize=(10, 4), dpi=140)
    ax.plot(episodes, reward_mean, alpha=0.35, label="reward mean")
    ax.plot(episodes, _rolling_mean(reward_mean, 20), linewidth=2, label="reward ma20")
    ax.set_title("Training Reward vs Episodes")
    ax.set_xlabel("Episodes")
    ax.set_ylabel("Episode Reward")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    ax.text(0.98, 0.03, summary_text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9, bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "gray"})
    fig.tight_layout()
    fig.savefig(plot_dir / "reward_vs_episodes.png")
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(10, 4), dpi=140)
    ax.plot(episodes, len_mean, alpha=0.35, label="len mean")
    ax.plot(episodes, _rolling_mean(len_mean, 20), linewidth=2, label="len ma20")
    ax.set_title("Episode Length vs Episodes")
    ax.set_xlabel("Episodes")
    ax.set_ylabel("Episode Length")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    ax.text(0.98, 0.03, summary_text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9, bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "gray"})
    fig.tight_layout()
    fig.savefig(plot_dir / "length_vs_episodes.png")
    plt.close(fig)

    def _valid(series: list[float]) -> bool:
        return any(not math.isnan(v) for v in series)

    coverage_mean = [float(row.get("coverage_fraction_mean", float("nan"))) for row in history]
    if _valid(coverage_mean):
        fig, ax = plt.subplots(1, 1, figsize=(10, 4), dpi=140)
        ax.plot(episodes, coverage_mean, alpha=0.35, label="coverage mean")
        ax.plot(episodes, _rolling_mean(coverage_mean, 20), linewidth=2, label="coverage ma20")
        ax.set_title("Coverage Fraction vs Episodes")
        ax.set_xlabel("Episodes")
        ax.set_ylabel("Coverage")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left")
        ax.text(0.98, 0.03, summary_text, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9, bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "gray"})
        fig.tight_layout()
        fig.savefig(plot_dir / "coverage_vs_episodes.png")
        plt.close(fig)

    collision_rate = [float(row.get("collision_rate_mean", float("nan"))) for row in history]
    if _valid(collision_rate):
        fig, ax = plt.subplots(1, 1, figsize=(10, 4), dpi=140)
        ax.plot(episodes, collision_rate, alpha=0.35, label="collision rate")
        ax.plot(episodes, _rolling_mean(collision_rate, 20), linewidth=2, label="collision ma20")
        ax.set_title("Collision Rate vs Episodes")
        ax.set_xlabel("Episodes")
        ax.set_ylabel("Collision Rate")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left")
        ax.text(0.98, 0.03, summary_text, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9, bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "gray"})
        fig.tight_layout()
        fig.savefig(plot_dir / "collision_rate_vs_episodes.png")
        plt.close(fig)

    new_cells_total = [float(row.get("new_cells_total_mean", float("nan"))) for row in history]
    if _valid(new_cells_total):
        fig, ax = plt.subplots(1, 1, figsize=(10, 4), dpi=140)
        ax.plot(episodes, new_cells_total, alpha=0.35, label="new cells total")
        ax.plot(episodes, _rolling_mean(new_cells_total, 20), linewidth=2, label="new-cells ma20")
        ax.set_title("New Cells Per Episode vs Episodes")
        ax.set_xlabel("Episodes")
        ax.set_ylabel("New Cells")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left")
        ax.text(0.98, 0.03, summary_text, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9, bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "gray"})
        fig.tight_layout()
        fig.savefig(plot_dir / "new_cells_vs_episodes.png")
        plt.close(fig)

    sec_per_ep = [float(row.get("seconds_per_episode", float("nan"))) for row in history]
    if _valid(sec_per_ep):
        fig, ax = plt.subplots(1, 1, figsize=(10, 4), dpi=140)
        ax.plot(episodes, sec_per_ep, alpha=0.35, label="sec/episode")
        ax.plot(episodes, _rolling_mean(sec_per_ep, 20), linewidth=2, label="sec/episode ma20")
        ax.set_title("Wall Time Per Episode vs Episodes")
        ax.set_xlabel("Episodes")
        ax.set_ylabel("Seconds / Episode")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left")
        ax.text(0.98, 0.03, summary_text, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9, bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "gray"})
        fig.tight_layout()
        fig.savefig(plot_dir / "seconds_per_episode_vs_episodes.png")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Aggregate multi-seed plots  (mean ± std)
# ---------------------------------------------------------------------------

_SEED_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]

_AGG_METRICS = [
    ("episode_reward_mean",    "Training Reward",             "Episode Reward",    None),
    ("coverage_fraction_mean", "Coverage Fraction",           "Coverage Fraction", (-0.02, 1.02)),
    ("collision_rate_mean",    "Collision Rate",              "Collision Rate",    (-0.02, 1.02)),
    ("new_cells_total_mean",   "New Cells Per Episode",       "New Cells",         None),
    ("episode_len_mean",       "Episode Length",              "Steps",             None),
]


def _save_multiseed_plots(
    all_histories: list[list[dict]],
    all_seeds: list[int],
    agg_dir: Path,
    num_seeds: int,
    target_coverage: float,
) -> None:
    """Produce aggregate mean±std plots across all seeds."""
    agg_dir.mkdir(parents=True, exist_ok=True)

    valid = [(h, s) for h, s in zip(all_histories, all_seeds) if len(h) >= 1]
    if not valid:
        print("  [aggregate] No valid seed histories — skipping aggregate plots")
        return

    valid_histories, valid_seeds = zip(*valid)

    # Build a common episode grid spanning all seeds
    max_ep = max(h[-1]["episodes_total"] for h in valid_histories)
    N_GRID = 300
    x_grid = np.linspace(0, max_ep, N_GRID)

    for metric_key, title, ylabel, ylim in _AGG_METRICS:
        interp_curves: list[np.ndarray] = []
        seed_eps: list[np.ndarray] = []
        seed_vals: list[np.ndarray] = []

        for hist in valid_histories:
            eps = np.array([float(r["episodes_total"]) for r in hist])
            vals = np.array([float(r.get(metric_key, float("nan"))) for r in hist])
            # Drop NaN rows
            ok = np.isfinite(vals)
            if ok.sum() < 2:
                continue
            seed_eps.append(eps[ok])
            seed_vals.append(vals[ok])
            interp_curves.append(np.interp(x_grid, eps[ok], vals[ok]))

        if not interp_curves:
            continue

        arr = np.array(interp_curves)  # shape (n_valid_seeds, N_GRID)
        mean_curve = np.mean(arr, axis=0)
        std_curve = np.std(arr, axis=0)

        fig, ax = plt.subplots(figsize=(11, 5), dpi=140)

        # Individual seed traces (thin, semi-transparent)
        for i, (se, sv) in enumerate(zip(seed_eps, seed_vals)):
            color = _SEED_COLORS[i % len(_SEED_COLORS)]
            ax.plot(se, sv, alpha=0.20, linewidth=0.9, color=color,
                    label=f"seed {valid_seeds[i]}" if i < 5 else None)

        # Mean ± std band
        ax.fill_between(
            x_grid, mean_curve - std_curve, mean_curve + std_curve,
            alpha=0.25, color="steelblue", label="mean ± 1 std"
        )
        ax.plot(x_grid, mean_curve, linewidth=2.2, color="steelblue",
                label=f"mean (n={len(interp_curves)})")

        # Rolling mean of the aggregate mean for clarity
        rm = _rolling_mean(mean_curve.tolist(), 20)
        ax.plot(x_grid, rm, linewidth=1.5, color="navy", linestyle="--", label="mean ma20")

        # Coverage target reference line
        if metric_key == "coverage_fraction_mean":
            ax.axhline(target_coverage, color="red", linewidth=1.2, linestyle=":",
                       label=f"target {target_coverage*100:.0f}%")

        ax.set_title(f"{title} — {num_seeds} Seeds (mean ± std)")
        ax.set_xlabel("Episodes")
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        fname = agg_dir / f"{metric_key}_multiseed.png"
        fig.savefig(fname)
        plt.close(fig)
        print(f"  [aggregate] saved {fname.name}")

    # Also save a combined 2×2 summary figure
    metrics_2x2 = [
        ("episode_reward_mean",    "Reward",       "Episode Reward",    None),
        ("coverage_fraction_mean", "Coverage",     "Coverage Fraction", (-0.02, 1.02)),
        ("collision_rate_mean",    "Collision",    "Collision Rate",    (-0.02, 1.02)),
        ("new_cells_total_mean",   "New Cells",    "New Cells",         None),
    ]
    fig2, axes = plt.subplots(2, 2, figsize=(14, 8), dpi=140)
    axes_flat = axes.flatten()

    for ax, (mkey, mtitle, mylabel, mylim) in zip(axes_flat, metrics_2x2):
        curves_2x2 = []
        for hist in valid_histories:
            eps = np.array([float(r["episodes_total"]) for r in hist])
            vals = np.array([float(r.get(mkey, float("nan"))) for r in hist])
            ok = np.isfinite(vals)
            if ok.sum() < 2:
                continue
            curves_2x2.append(np.interp(x_grid, eps[ok], vals[ok]))

        if not curves_2x2:
            ax.set_visible(False)
            continue

        arr2 = np.array(curves_2x2)
        m2 = np.mean(arr2, axis=0)
        s2 = np.std(arr2, axis=0)

        ax.fill_between(x_grid, m2 - s2, m2 + s2, alpha=0.25, color="steelblue")
        ax.plot(x_grid, m2, linewidth=2, color="steelblue", label=f"mean (n={len(curves_2x2)})")
        rm2 = _rolling_mean(m2.tolist(), 20)
        ax.plot(x_grid, rm2, linewidth=1.3, color="navy", linestyle="--")

        if mkey == "coverage_fraction_mean":
            ax.axhline(target_coverage, color="red", linewidth=1.0, linestyle=":",
                       label=f"target {target_coverage*100:.0f}%")

        ax.set_title(mtitle)
        ax.set_xlabel("Episodes")
        ax.set_ylabel(mylabel)
        if mylim is not None:
            ax.set_ylim(*mylim)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=7)

    fig2.suptitle(f"PPO Mining Env — {num_seeds} Seeds Summary", fontsize=13, y=1.01)
    fig2.tight_layout()
    fig2.savefig(agg_dir / "summary_2x2_multiseed.png", bbox_inches="tight")
    plt.close(fig2)
    print(f"  [aggregate] saved summary_2x2_multiseed.png")


# ---------------------------------------------------------------------------
# Single-seed training loop
# ---------------------------------------------------------------------------

def run_single_seed(
    args: argparse.Namespace,
    seed: int,
    seed_run_dir: Path,
    env_name: str,
) -> dict:
    """
    Run PPO for one seed. Returns a summary dict with keys:
      history, seed, stop_reason, episodes_total, timesteps_total,
      best_reward, final_coverage
    """
    ckpt_dir = seed_run_dir / "checkpoints"
    plot_dir = seed_run_dir / "plots"
    seed_run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    cfg_dict = env_config_from_args(args, seed)
    resolved_cfg = build_env_config(cfg_dict)

    # ---- save config snapshot ----
    config_snapshot = {
        "seed": int(seed),
        "mode": args.mode,
        "env_config": cfg_dict,
        "train": {
            "train_batch_size": int(args.train_batch_size),
            "sgd_minibatch_size": int(args.sgd_minibatch_size),
            "num_sgd_iter": int(args.num_sgd_iter),
            "lr": float(args.lr),
            "gamma": float(args.gamma),
            "lambda": float(args.gae_lambda),
            "entropy_coeff": float(args.entropy_coeff),
            "num_workers": int(args.num_workers),
        },
        "termination": {
            "target_coverage": float(args.target_coverage),
            "target_coverage_window": int(args.target_coverage_window),
            "coverage_drop_threshold": float(args.coverage_drop_threshold),
            "effective_map_fraction": float(args.effective_map_fraction),
        },
        "artifacts": {
            "xml_path": str(resolved_cfg.xml_path),
            "tunnel_polygon_pkl": str(resolved_cfg.tunnel_polygon_pkl),
            "tunnel_polygon_sha256": _sha256_file(Path(resolved_cfg.tunnel_polygon_pkl)),
        },
    }
    with open(seed_run_dir / "config_snapshot.json", "w", encoding="utf-8") as f:
        json.dump(config_snapshot, f, indent=2)

    # ---- build model config ----
    model_cfg: dict[str, Any] = {
        "fcnet_hiddens": [256, 256],
        "fcnet_activation": "relu",
    }
    if args.policy_model == "lstm":
        model_cfg.update({
            "use_lstm": True,
            "lstm_cell_size": int(args.lstm_cell_size),
            "max_seq_len": int(args.max_seq_len),
        })
    else:
        model_cfg["use_lstm"] = False

    training_kwargs: dict[str, Any] = {
        "train_batch_size": args.train_batch_size,
        "sgd_minibatch_size": args.sgd_minibatch_size,
        "num_sgd_iter": args.num_sgd_iter,
        "lr": args.lr,
        "gamma": args.gamma,
        "lambda_": args.gae_lambda,
        "clip_param": 0.2,
        "entropy_coeff": args.entropy_coeff,
        "vf_loss_coeff": 0.5,
        "grad_clip": 0.5,
        "model": model_cfg,
    }

    algo_cfg = (
        PPOConfig()
        .framework("torch")
        .environment(env=env_name, env_config=cfg_dict, disable_env_checking=True)
        .resources(num_gpus=args.num_gpus)
        .rollouts(
            num_rollout_workers=args.num_workers,
            num_envs_per_worker=max(1, int(args.num_envs_per_worker)),
        )
        .training(**training_kwargs)
        .callbacks(MiningPPOCallbacks)
        .debugging(seed=seed, log_level="WARN")
    )

    algo = algo_cfg.build()

    # ---- training state ----
    history: list[dict] = []
    reward_window: deque[float] = deque(maxlen=args.summary_window)
    len_window: deque[float] = deque(maxlen=args.summary_window)
    sec_per_ep_window: deque[float] = deque(maxlen=args.summary_window)
    coverage_window: deque[float] = deque(maxlen=max(1, int(args.target_coverage_window)))

    iter_idx = 0
    timesteps = 0
    prev_timesteps = 0
    episodes_total = 0
    best_reward = -math.inf
    current_max_steps = int(args.max_steps)
    last_adaptive_raise_iter = 0

    next_print_episode = max(1, int(args.print_every_iters))
    next_plot_episode = max(1, int(args.plot_every_iters))
    print_interval = max(1, int(args.print_every_iters))
    plot_interval = max(1, int(args.plot_every_iters))
    block_size = max(1, int(args.block_summary_iters))

    block_start_episode = 1
    block_episode_count = 0
    block_coverage_sum = 0.0
    block_collision_rate_sum = 0.0
    block_sec_per_ep_sum = 0.0
    block_coverage_count = 0
    block_collision_rate_count = 0
    block_sec_per_ep_count = 0

    best_coverage = float("nan")
    best_rolling_coverage = float("nan")  # track best rolling for drop detection
    prev_coverage_mean = float("nan")
    target_reached = False
    early_stopped = False
    stop_reason = "budget"

    try:
        while True:
            if args.total_timesteps is not None and timesteps >= args.total_timesteps:
                stop_reason = "budget_timesteps"
                break
            if args.total_episodes is not None and episodes_total >= args.total_episodes:
                stop_reason = "budget_episodes"
                break

            iter_idx += 1
            iter_t0 = time.time()
            result = algo.train()
            iter_wall_s = max(time.time() - iter_t0, 1e-9)

            timesteps = int(result.get("timesteps_total", timesteps))
            episodes_total = int(result.get("episodes_total", episodes_total))
            episodes_this_iter = int(result.get("episodes_this_iter", 0))
            delta_timesteps = max(0, timesteps - prev_timesteps)
            steps_per_sec = float(delta_timesteps / iter_wall_s)
            prev_timesteps = timesteps

            ep_reward_mean = float(result.get("episode_reward_mean", float("nan")))
            ep_len_mean = float(result.get("episode_len_mean", float("nan")))
            custom_metrics = result.get("custom_metrics", {})
            coverage_fraction_raw_mean = float(
                custom_metrics.get("coverage_fraction_mean", float("nan"))
            )
            coverage_fraction_mean = _normalize_coverage(
                coverage_fraction_raw_mean,
                float(args.effective_map_fraction),
            )
            collision_rate_mean = float(custom_metrics.get("collision_rate_mean", float("nan")))
            new_cells_total_mean = float(custom_metrics.get("new_cells_total_mean", float("nan")))
            collision_steps_mean = float(custom_metrics.get("collision_steps_mean", float("nan")))
            budget_utilization_mean = float(custom_metrics.get("budget_utilization_mean", float("nan")))
            milestone_75_rate_mean = float(custom_metrics.get("milestone_75_rate_mean", float("nan")))
            minimap_mean = float(custom_metrics.get("minimap_mean_mean", float("nan")))
            frontier_alignment_mean = float(custom_metrics.get("frontier_alignment_mean", float("nan")))
            coverage_delta_iter = float("nan")

            if episodes_this_iter > 0 and math.isfinite(coverage_fraction_mean):
                if math.isfinite(prev_coverage_mean):
                    coverage_delta_iter = coverage_fraction_mean - prev_coverage_mean
                prev_coverage_mean = coverage_fraction_mean
                for _ in range(episodes_this_iter):
                    coverage_window.append(float(coverage_fraction_mean))

            if ep_reward_mean > best_reward:
                best_reward = ep_reward_mean

            hist_stats = result.get("hist_stats", {})
            hist_rewards = list(hist_stats.get("episode_reward", []))
            hist_lens = list(hist_stats.get("episode_lengths", []))

            if episodes_this_iter > 0:
                if hist_rewards:
                    new_rewards = (
                        hist_rewards[-episodes_this_iter:]
                        if len(hist_rewards) >= episodes_this_iter else hist_rewards
                    )
                    new_lens = (
                        hist_lens[-episodes_this_iter:]
                        if len(hist_lens) >= episodes_this_iter else hist_lens
                    )
                    if len(new_lens) < len(new_rewards):
                        new_lens = [float(ep_len_mean) for _ in new_rewards]
                else:
                    if math.isfinite(ep_reward_mean) and math.isfinite(ep_len_mean):
                        new_rewards = [float(ep_reward_mean)] * episodes_this_iter
                        new_lens = [float(ep_len_mean)] * episodes_this_iter
                    else:
                        new_rewards = []
                        new_lens = []
                for r in new_rewards:
                    reward_window.append(float(r))
                for l in new_lens:
                    len_window.append(float(l))

            seconds_per_completed_episode = (
                float(iter_wall_s / episodes_this_iter) if episodes_this_iter > 0 else float("nan")
            )
            if episodes_this_iter > 0 and math.isfinite(seconds_per_completed_episode):
                for _ in range(episodes_this_iter):
                    sec_per_ep_window.append(seconds_per_completed_episode)

            if episodes_this_iter > 0:
                if math.isfinite(coverage_fraction_mean):
                    block_coverage_sum += coverage_fraction_mean * episodes_this_iter
                    block_coverage_count += episodes_this_iter
                    best_coverage = (
                        coverage_fraction_mean
                        if not math.isfinite(best_coverage)
                        else max(best_coverage, coverage_fraction_mean)
                    )
                if math.isfinite(collision_rate_mean):
                    block_collision_rate_sum += collision_rate_mean * episodes_this_iter
                    block_collision_rate_count += episodes_this_iter
                if math.isfinite(seconds_per_completed_episode):
                    block_sec_per_ep_sum += seconds_per_completed_episode * episodes_this_iter
                    block_sec_per_ep_count += episodes_this_iter
                block_episode_count += episodes_this_iter

                if block_episode_count >= block_size:
                    block_end_episode = block_start_episode + block_episode_count - 1
                    print(
                        _block_summary_box(
                            block_start_episode=block_start_episode,
                            block_end_episode=block_end_episode,
                            avg_coverage=_safe_weighted_mean(block_coverage_sum, block_coverage_count),
                            avg_collision_rate=_safe_weighted_mean(
                                block_collision_rate_sum, block_collision_rate_count
                            ),
                            avg_sec_per_episode=_safe_weighted_mean(
                                block_sec_per_ep_sum, block_sec_per_ep_count
                            ),
                        )
                    )
                    block_start_episode = episodes_total + 1
                    block_episode_count = 0
                    block_coverage_sum = 0.0
                    block_collision_rate_sum = 0.0
                    block_sec_per_ep_sum = 0.0
                    block_coverage_count = 0
                    block_collision_rate_count = 0
                    block_sec_per_ep_count = 0

            avg_reward_100 = (
                float(sum(reward_window) / len(reward_window)) if reward_window else float("nan")
            )
            avg_len_100 = (
                float(sum(len_window) / len(len_window)) if len_window else float("nan")
            )
            avg_sec_per_ep_100 = (
                float(sum(sec_per_ep_window) / len(sec_per_ep_window))
                if sec_per_ep_window else float("nan")
            )

            row = {
                "iter": iter_idx,
                "timesteps_total": timesteps,
                "episodes_total": episodes_total,
                "episodes_this_iter": episodes_this_iter,
                "episode_reward_mean": ep_reward_mean,
                "episode_len_mean": ep_len_mean,
                "coverage_fraction_raw_mean": coverage_fraction_raw_mean,
                "coverage_fraction_mean": coverage_fraction_mean,
                "coverage_delta_iter": coverage_delta_iter,
                "coverage_window_mean": (
                    float(sum(coverage_window) / len(coverage_window))
                    if coverage_window else float("nan")
                ),
                "collision_rate_mean": collision_rate_mean,
                "new_cells_total_mean": new_cells_total_mean,
                "collision_steps_mean": collision_steps_mean,
                "budget_utilization_mean": budget_utilization_mean,
                "milestone_75_rate_mean": milestone_75_rate_mean,
                "minimap_mean": minimap_mean,
                "frontier_alignment_mean": frontier_alignment_mean,
                "best_episode_reward_mean": best_reward,
                "avg_reward_last_window": avg_reward_100,
                "avg_len_last_window": avg_len_100,
                "avg_seconds_per_episode_last_window": avg_sec_per_ep_100,
                "seconds_per_episode": seconds_per_completed_episode,
                "iter_wall_s": iter_wall_s,
                "steps_per_sec": steps_per_sec,
                "seed": seed,
            }
            history.append(row)

            # ---- termination checks ----

            if coverage_window and len(coverage_window) == coverage_window.maxlen:
                rolling_cov = float(sum(coverage_window) / len(coverage_window))

                # (1) Success: rolling mean reached target coverage (90%)
                if rolling_cov >= float(args.target_coverage):
                    print(
                        f"  [seed {seed}] TARGET REACHED at episode {episodes_total}: "
                        f"rolling_mean={_fmt_float(100.0 * rolling_cov, 2)}% >= "
                        f"target={_fmt_float(100.0 * float(args.target_coverage), 2)}%"
                    )
                    target_reached = True
                    stop_reason = "target_coverage_reached"
                    break

                # (2) Early stop: coverage dropped >threshold from best rolling mean
                if math.isfinite(best_rolling_coverage):
                    drop = best_rolling_coverage - rolling_cov
                    if drop > float(args.coverage_drop_threshold):
                        print(
                            f"  [seed {seed}] EARLY STOP at episode {episodes_total}: "
                            f"rolling coverage dropped {_fmt_float(100.0 * drop, 2)}% "
                            f"(best={_fmt_float(100.0 * best_rolling_coverage, 2)}% → "
                            f"now={_fmt_float(100.0 * rolling_cov, 2)}%), "
                            f"threshold={_fmt_float(100.0 * float(args.coverage_drop_threshold), 2)}%"
                        )
                        early_stopped = True
                        stop_reason = "coverage_drop_early_stop"
                        break

                # Update best rolling coverage seen so far
                if (not math.isfinite(best_rolling_coverage)
                        or rolling_cov > best_rolling_coverage):
                    best_rolling_coverage = rolling_cov

            if episodes_this_iter > 0:
                cov_pct = (
                    100.0 * coverage_fraction_mean
                    if math.isfinite(coverage_fraction_mean) else float("nan")
                )
                print(
                    f"  [seed {seed}] ep={episodes_total} "
                    f"cov={_fmt_float(cov_pct, 2)}% "
                    f"col={_fmt_float(collision_rate_mean, 3)} "
                    f"sec/ep={_fmt_float(seconds_per_completed_episode, 3)}"
                )

            # Adaptive max-steps
            if args.adaptive_max_steps and current_max_steps < args.adaptive_max_steps_ceiling:
                can_check = episodes_total >= int(args.adaptive_max_steps_min_episodes)
                cooldown_ok = (iter_idx - last_adaptive_raise_iter) >= int(
                    args.adaptive_max_steps_cooldown_iters
                )
                near_budget = (
                    math.isfinite(ep_len_mean)
                    and ep_len_mean >= float(args.adaptive_max_steps_threshold) * float(current_max_steps)
                )
                if can_check and cooldown_ok and near_budget:
                    raised = int(math.ceil(float(current_max_steps) * float(args.adaptive_max_steps_scale)))
                    new_max_steps = min(
                        int(args.adaptive_max_steps_ceiling), max(current_max_steps + 1, raised)
                    )
                    if new_max_steps > current_max_steps:
                        _set_algo_max_steps(algo, new_max_steps)
                        current_max_steps = new_max_steps
                        last_adaptive_raise_iter = iter_idx

            # Checkpoint
            if iter_idx % args.checkpoint_every_iters == 0:
                ckpt_obj = algo.save(checkpoint_dir=str(ckpt_dir))
                ckpt_path = str(getattr(getattr(ckpt_obj, "checkpoint", None), "path", ckpt_obj))
                print(f"  [seed {seed}] checkpoint: {ckpt_path}")
                # Keep only 2 most recent
                ckpt_dirs = sorted(
                    [d for d in ckpt_dir.iterdir() if d.is_dir()],
                    key=lambda d: d.stat().st_mtime, reverse=True,
                )
                for old_ckpt in ckpt_dirs[2:]:
                    import shutil as sh
                    sh.rmtree(old_ckpt, ignore_errors=True)

            while episodes_total >= next_print_episode:
                box = _summary_box(
                    title=f"Episode Summary @ {next_print_episode} [seed {seed}]",
                    episode=next_print_episode,
                    coverage_now=coverage_fraction_mean,
                    collision_rate_now=collision_rate_mean,
                    sec_per_episode_now=seconds_per_completed_episode,
                )
                print(box)
                next_print_episode += print_interval

            if episodes_total >= next_plot_episode:
                summary_text = (
                    f"seed={seed}\n"
                    f"last{len(reward_window)}\n"
                    f"coverage={_fmt_float(100.0 * coverage_fraction_mean if math.isfinite(coverage_fraction_mean) else float('nan'), 2)}%\n"
                    f"collision={_fmt_float(collision_rate_mean, 3)}\n"
                    f"episode={episodes_total}"
                )
                _save_training_plots(history, plot_dir, summary_text=summary_text)
                print(f"  [seed {seed}] plots refreshed at {plot_dir}")
                while episodes_total >= next_plot_episode:
                    next_plot_episode += plot_interval

        # Final checkpoint
        final_ckpt_obj = algo.save(checkpoint_dir=str(ckpt_dir))
        final_ckpt_path = str(
            getattr(getattr(final_ckpt_obj, "checkpoint", None), "path", final_ckpt_obj)
        )
        print(f"  [seed {seed}] final checkpoint: {final_ckpt_path}")

        final_cov = history[-1].get("coverage_fraction_mean", float("nan")) if history else float("nan")
        summary_text = (
            f"seed={seed}\n"
            f"last{len(reward_window)}\n"
            f"coverage={_fmt_float(100.0 * final_cov if math.isfinite(final_cov) else float('nan'), 2)}%\n"
            f"collision={_fmt_float(history[-1].get('collision_rate_mean', float('nan')) if history else float('nan'), 3)}\n"
            f"episode={episodes_total}\n"
            f"stop={stop_reason}"
        )
        _save_training_plots(history, plot_dir, summary_text=summary_text)

    finally:
        algo.stop()

        # ---- save per-seed artifacts ----
        seed_summary = {
            "seed": int(seed),
            "stop_reason": stop_reason,
            "target_coverage_reached": bool(target_reached),
            "early_stopped": bool(early_stopped),
            "total_iters": iter_idx,
            "timesteps_total": timesteps,
            "episodes_total": episodes_total,
            "best_episode_reward_mean": best_reward,
            "best_rolling_coverage": float(best_rolling_coverage) if math.isfinite(best_rolling_coverage) else None,
            "final_coverage": float(history[-1].get("coverage_fraction_mean", float("nan"))) if history else None,
            "last": history[-1] if history else {},
        }
        with open(seed_run_dir / "training_summary.json", "w", encoding="utf-8") as f:
            json.dump(seed_summary, f, indent=2)

        summary_flat: dict[str, Any] = {}
        _flatten_for_csv("", seed_summary, summary_flat)
        with open(seed_run_dir / "training_summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["key", "value"])
            for key in sorted(summary_flat.keys()):
                writer.writerow([key, summary_flat[key]])

        with open(seed_run_dir / "training_history.jsonl", "w", encoding="utf-8") as f:
            for row in history:
                f.write(json.dumps(row) + "\n")

        if history:
            fieldnames = sorted({k for row in history for k in row.keys()})
            with open(seed_run_dir / "training_history.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in history:
                    writer.writerow({k: row.get(k) for k in fieldnames})

    return {
        "history": history,
        "seed": seed,
        "stop_reason": stop_reason,
        "target_coverage_reached": target_reached,
        "early_stopped": early_stopped,
        "episodes_total": episodes_total,
        "timesteps_total": timesteps,
        "best_reward": best_reward,
        "best_rolling_coverage": best_rolling_coverage,
        "final_coverage": (
            float(history[-1].get("coverage_fraction_mean", float("nan"))) if history else float("nan")
        ),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = apply_mode_defaults(parse_args())
    seeds = _resolve_seeds(args)
    num_seeds = len(seeds)

    # ---- disk space check ----
    import shutil
    stat = shutil.disk_usage(Path.cwd())
    free_gb = stat.free / (1024 ** 3)
    if args.mode == "full" and free_gb < 50:
        print("=" * 90)
        print(f"WARNING: Only {free_gb:.1f} GB disk space available.")
        print("Full mode may need 50+ GB. Aggressive checkpoint cleanup (keep 2) is enabled.")
        print("=" * 90)
    elif args.mode == "rapid" and free_gb < 2:
        raise RuntimeError(f"Insufficient disk space: {free_gb:.1f} GB. Need at least 2 GB.")

    # ---- run directory (ppo_{YYYYMMDD_HHMMSS}_{N}seeds) ----
    run_root = Path(args.run_dir)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_name = f"ppo_{stamp}_{num_seeds}seeds"
    run_dir = run_root / run_name
    agg_dir = run_dir / "aggregate_plots"
    run_dir.mkdir(parents=True, exist_ok=True)
    agg_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print(f"RLlib PPO Multi-Seed Training — {num_seeds} seeds")
    print("=" * 90)
    print(f"Run dir                  : {run_dir}")
    print(f"Mode                     : {args.mode}")
    print(f"Seeds                    : {seeds}")
    print(f"Num seeds                : {num_seeds}")
    raw_target = float(args.target_coverage) * float(args.effective_map_fraction)
    if args.total_timesteps is None:
        print(f"Stop criterion (budget)  : episodes_total >= {args.total_episodes}")
    elif args.total_episodes is None:
        print(f"Stop criterion (budget)  : timesteps_total >= {args.total_timesteps}")
    print(
        f"Coverage normalization   : 100% shown == "
        f"{100.0 * args.effective_map_fraction:.1f}% raw map coverage"
    )
    print(
        f"Stop criterion (target)  : rolling_mean_coverage >= "
        f"{100.0 * args.target_coverage:.1f}% over last {args.target_coverage_window} eps"
    )
    print(
        f"Equivalent raw target    : >= {100.0 * raw_target:.1f}% raw map coverage"
    )
    print(
        f"Early stop (drop)        : rolling_mean_coverage drops > "
        f"{100.0 * args.coverage_drop_threshold:.1f}% from peak"
    )
    print(f"Max steps/episode        : {args.max_steps}")
    print(f"Spawn mode               : {args.spawn_mode}")
    print(f"Workers / envs-per-worker: {args.num_workers} / {args.num_envs_per_worker}")
    print(f"Train batch / minibatch  : {args.train_batch_size} / {args.sgd_minibatch_size}")
    print(f"Policy model             : {args.policy_model}")
    print(f"LR / gamma / lambda      : {args.lr} / {args.gamma} / {args.gae_lambda}")
    print(f"Entropy coeff            : {args.entropy_coeff}")
    print("=" * 90)

    # ---- Ray init (one-time for all seeds) ----
    # Select a writable short path to satisfy AF_UNIX socket length constraints.
    ray_temp_dir = _choose_ray_temp_dir(args.ray_temp_dir)
    print(f"Ray temp dir             : {ray_temp_dir}")

    os.environ["OMP_NUM_THREADS"] = str(max(1, int(args.torch_num_threads)))
    os.environ["MKL_NUM_THREADS"] = str(max(1, int(args.torch_num_threads)))
    os.environ["OPENBLAS_NUM_THREADS"] = str(max(1, int(args.torch_num_threads)))
    os.environ["NUMEXPR_NUM_THREADS"] = str(max(1, int(args.torch_num_threads)))

    try:
        import torch
        torch.set_num_threads(max(1, int(args.torch_num_threads)))
        if hasattr(torch, "set_num_interop_threads"):
            torch.set_num_interop_threads(1)
    except Exception as exc:
        print(f"WARNING: Unable to set torch thread limits: {exc}")

    ray.init(
        ignore_reinit_error=True,
        include_dashboard=False,
        _temp_dir=str(ray_temp_dir),
        num_cpus=max(1, int(args.num_workers) + 1),
        object_store_memory=256 * 1024 * 1024,
        runtime_env=_build_ray_runtime_env(args.worker_blas_threads),
    )

    env_name = "MiningSingleAgentExplore-v0"
    register_env(env_name, env_creator)

    # ---- loop over seeds ----
    all_seed_results: list[dict] = []
    all_histories: list[list[dict]] = []
    wall_t0 = time.time()

    for seed_idx, seed in enumerate(seeds):
        print()
        print("=" * 90)
        print(f"  SEED {seed}  ({seed_idx + 1}/{num_seeds})")
        print("=" * 90)
        seed_run_dir = run_dir / f"seed_{seed}"
        seed_result = run_single_seed(args, seed, seed_run_dir, env_name)
        all_seed_results.append(seed_result)
        all_histories.append(seed_result["history"])
        print(
            f"  Seed {seed} done — stop={seed_result['stop_reason']} "
            f"  episodes={seed_result['episodes_total']} "
            f"  final_cov={_fmt_float(100.0 * seed_result['final_coverage'] if math.isfinite(seed_result['final_coverage']) else float('nan'), 2)}%"
        )

    total_wall_s = time.time() - wall_t0

    # ---- shutdown Ray ----
    ray.shutdown()

    # ---- aggregate plots ----
    print()
    print("=" * 90)
    print("  Generating aggregate mean±std plots ...")
    print("=" * 90)
    _save_multiseed_plots(
        all_histories=all_histories,
        all_seeds=seeds,
        agg_dir=agg_dir,
        num_seeds=num_seeds,
        target_coverage=args.target_coverage,
    )

    # ---- multi-seed summary ----
    final_coverages = [
        r["final_coverage"] for r in all_seed_results if math.isfinite(r["final_coverage"])
    ]
    best_rolling_coverages = [
        r["best_rolling_coverage"]
        for r in all_seed_results
        if math.isfinite(r["best_rolling_coverage"])
    ]
    all_episodes = [r["episodes_total"] for r in all_seed_results]
    all_rewards = [r["best_reward"] for r in all_seed_results if math.isfinite(r["best_reward"])]

    multiseed_summary = {
        "run_dir": str(run_dir),
        "run_name": run_name,
        "num_seeds": num_seeds,
        "seeds": seeds,
        "mode": args.mode,
        "target_coverage": float(args.target_coverage),
        "target_coverage_window": int(args.target_coverage_window),
        "coverage_drop_threshold": float(args.coverage_drop_threshold),
        "effective_map_fraction": float(args.effective_map_fraction),
        "total_wall_s": total_wall_s,
        "per_seed": [
            {
                "seed": r["seed"],
                "stop_reason": r["stop_reason"],
                "target_coverage_reached": r["target_coverage_reached"],
                "early_stopped": r["early_stopped"],
                "episodes_total": r["episodes_total"],
                "timesteps_total": r["timesteps_total"],
                "best_reward": float(r["best_reward"]),
                "best_rolling_coverage": (
                    float(r["best_rolling_coverage"])
                    if math.isfinite(r["best_rolling_coverage"]) else None
                ),
                "final_coverage": (
                    float(r["final_coverage"]) if math.isfinite(r["final_coverage"]) else None
                ),
            }
            for r in all_seed_results
        ],
        "aggregate": {
            "final_coverage_mean": (
                float(np.mean(final_coverages)) if final_coverages else None
            ),
            "final_coverage_std": (
                float(np.std(final_coverages)) if final_coverages else None
            ),
            "best_rolling_coverage_mean": (
                float(np.mean(best_rolling_coverages)) if best_rolling_coverages else None
            ),
            "best_rolling_coverage_std": (
                float(np.std(best_rolling_coverages)) if best_rolling_coverages else None
            ),
            "episodes_mean": float(np.mean(all_episodes)),
            "episodes_std": float(np.std(all_episodes)),
            "best_reward_mean": float(np.mean(all_rewards)) if all_rewards else None,
            "best_reward_std": float(np.std(all_rewards)) if all_rewards else None,
            "seeds_reached_target": sum(1 for r in all_seed_results if r["target_coverage_reached"]),
            "seeds_early_stopped": sum(1 for r in all_seed_results if r["early_stopped"]),
        },
    }

    with open(run_dir / "multiseed_summary.json", "w", encoding="utf-8") as f:
        json.dump(multiseed_summary, f, indent=2)

    # ---- final printout ----
    print()
    print("=" * 90)
    print(f"Multi-Seed Training Complete — {num_seeds} seeds")
    print("=" * 90)
    print(f"Run dir              : {run_dir}")
    print(f"Total wall time      : {total_wall_s / 3600:.2f} h")
    print()
    print(f"{'Seed':>8}  {'Stop Reason':<30}  {'Episodes':>10}  {'FinalCov%':>10}  {'BestRoll%':>10}")
    print("-" * 76)
    for r in all_seed_results:
        fc = f"{100.0 * r['final_coverage']:.2f}%" if math.isfinite(r["final_coverage"]) else "n/a"
        brc = f"{100.0 * r['best_rolling_coverage']:.2f}%" if math.isfinite(r["best_rolling_coverage"]) else "n/a"
        print(f"{r['seed']:>8}  {r['stop_reason']:<30}  {r['episodes_total']:>10}  {fc:>10}  {brc:>10}")
    print()
    agg = multiseed_summary["aggregate"]
    if agg["final_coverage_mean"] is not None:
        print(
            f"Final coverage       : {100.0 * agg['final_coverage_mean']:.2f}% "
            f"± {100.0 * agg['final_coverage_std']:.2f}%"
        )
    if agg["best_rolling_coverage_mean"] is not None:
        print(
            f"Best rolling cov     : {100.0 * agg['best_rolling_coverage_mean']:.2f}% "
            f"± {100.0 * agg['best_rolling_coverage_std']:.2f}%"
        )
    print(
        f"Seeds hit target     : {agg['seeds_reached_target']}/{num_seeds}"
    )
    print(
        f"Seeds early stopped  : {agg['seeds_early_stopped']}/{num_seeds}"
    )
    print()
    print(f"Aggregate plots      : {agg_dir}")
    print(f"Summary JSON         : {run_dir / 'multiseed_summary.json'}")
    print("=" * 90)


if __name__ == "__main__":
    main()
