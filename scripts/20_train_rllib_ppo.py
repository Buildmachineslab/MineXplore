#!/usr/bin/env python3
"""Train PPO on the exploration-focused mining environment using RLlib."""

from __future__ import annotations

import argparse
import atexit
import csv
import fcntl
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

import matplotlib.pyplot as plt
import ray
from ray.rllib.algorithms.callbacks import DefaultCallbacks
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env

# Allow running this script directly from scripts/ while importing project modules.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mining_env.config import EnvConfig
from mining_env.single_agent_env import SingleAgentMiningEnv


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
        "num_workers": 1,
    },
}


_RUN_LOCK_HANDLE = None


def _acquire_single_run_lock(lock_path: Path) -> None:
    """Prevent accidental concurrent full-training runs on one machine."""
    global _RUN_LOCK_HANDLE

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.seek(0)
        owner = handle.read().strip()
        owner_msg = owner if owner else "unknown"
        handle.close()
        raise RuntimeError(
            "Another training process is already running "
            f"(lock={lock_path}, owner_pid={owner_msg}). "
            "Stop the other run or pass --allow-concurrent-runs."
        ) from exc

    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    _RUN_LOCK_HANDLE = handle

    def _release() -> None:
        global _RUN_LOCK_HANDLE
        if _RUN_LOCK_HANDLE is None:
            return
        try:
            _RUN_LOCK_HANDLE.seek(0)
            _RUN_LOCK_HANDLE.truncate()
            fcntl.flock(_RUN_LOCK_HANDLE.fileno(), fcntl.LOCK_UN)
        finally:
            _RUN_LOCK_HANDLE.close()
            _RUN_LOCK_HANDLE = None

    atexit.register(_release)


def _build_ray_runtime_env(worker_blas_threads: int) -> dict[str, Any]:
    # Package the project module for workers instead of mutating PYTHONPATH.
    threads = str(max(1, int(worker_blas_threads)))
    return {
        "py_modules": [str(REPO_ROOT / "mining_env")],
        "env_vars": {
            "OMP_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
        },
    }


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
        episode.custom_metrics["local_minimap_mean"] = float(
            info.get("local_minimap_mean", info.get("minimap_mean", 0.0))
        )
        episode.custom_metrics["nav_memory_fraction"] = float(info.get("nav_memory_fraction", 0.0))
        global_map_mean = info.get("global_map_mean")
        if isinstance(global_map_mean, (int, float)) and math.isfinite(float(global_map_mean)):
            episode.custom_metrics["global_map_mean"] = float(global_map_mean)
        episode.custom_metrics["safety_front_min_m"] = float(info.get("safety_front_min_m", 0.0))
        episode.custom_metrics["safety_filter_applied_rate"] = float(
            bool(info.get("safety_filter_applied", False))
        )
        episode.custom_metrics["frontier_alignment"] = float(info.get("frontier_alignment", 0.0))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RLlib PPO on exploration mining env")

    parser.add_argument("--mode", type=str, default="full", choices=["rapid", "full"])

    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--total-episodes", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)

    parser.add_argument("--spawn-mode", type=str, default="region_a")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--active-map-fraction",
        type=float,
        default=1.0,
        help="Fraction of tunnel x-extent kept active (1.0 = full mine).",
    )
    parser.add_argument(
        "--coverage-target-fraction",
        type=float,
        default=1.0,
        help="Map fraction treated as 100%% exploration coverage (1.0 = full tunnel).",
    )

    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--num-envs-per-worker", type=int, default=1)
    parser.add_argument("--num-gpus", type=int, default=0)
    parser.add_argument("--policy-model", type=str, default="mlp", choices=["mlp", "lstm"])
    parser.add_argument("--lstm-cell-size", type=int, default=256)
    parser.add_argument("--max-seq-len", type=int, default=20)
    parser.add_argument("--torch-num-threads", type=int, default=4)
    parser.add_argument("--worker-blas-threads", type=int, default=1)

    parser.add_argument("--train-batch-size", type=int, default=None)
    parser.add_argument("--sgd-minibatch-size", type=int, default=None)
    parser.add_argument("--num-sgd-iter", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--clip-param", type=float, default=0.15)
    parser.add_argument("--entropy-coeff", type=float, default=0.01)
    parser.add_argument("--vf-loss-coeff", type=float, default=0.5)
    parser.add_argument("--grad-clip", type=float, default=0.5)
    parser.add_argument("--kl-coeff", type=float, default=0.2)
    parser.add_argument("--kl-target", type=float, default=0.01)
    parser.add_argument("--rollout-fragment-length", type=int, default=256)
    parser.add_argument(
        "--batch-mode",
        type=str,
        default="truncate_episodes",
        choices=["truncate_episodes", "complete_episodes"],
    )

    parser.add_argument("--checkpoint-every-iters", type=int, default=10)
    parser.add_argument("--print-every-episodes", "--print-every-iters", dest="print_every_iters", type=int, default=10)
    parser.add_argument("--plot-every-episodes", "--plot-every-iters", dest="plot_every_iters", type=int, default=5000)
    parser.add_argument("--summary-window", type=int, default=100)
    parser.add_argument("--block-summary-episodes", "--block-summary-iters", dest="block_summary_iters", type=int, default=100)
    parser.add_argument("--iter-log-every-iters", type=int, default=1)

    parser.add_argument("--adaptive-max-steps", action="store_true")
    parser.add_argument("--adaptive-max-steps-threshold", type=float, default=0.95)
    parser.add_argument("--adaptive-max-steps-scale", type=float, default=1.20)
    parser.add_argument("--adaptive-max-steps-ceiling", type=int, default=40000)
    parser.add_argument("--adaptive-max-steps-min-episodes", type=int, default=50)
    parser.add_argument("--adaptive-max-steps-cooldown-iters", type=int, default=5)

    parser.add_argument("--run-dir", type=str, default="outputs/rllib_runs")
    parser.add_argument("--ray-temp-dir", type=str, default=None)
    parser.add_argument("--ray-object-store-mb", type=int, default=192)
    parser.add_argument(
        "--allow-concurrent-runs",
        action="store_true",
        help="Allow multiple training runs at once (default enforces single active run).",
    )

    parser.add_argument("--collapse-recovery", dest="collapse_recovery", action="store_true")
    parser.add_argument("--no-collapse-recovery", dest="collapse_recovery", action="store_false")
    parser.set_defaults(collapse_recovery=True)
    parser.add_argument("--collapse-warmup-iters", type=int, default=40)
    parser.add_argument("--collapse-min-best-coverage", type=float, default=0.12)
    parser.add_argument("--collapse-coverage-drop-ratio", type=float, default=0.35)
    parser.add_argument("--collapse-collision-threshold", type=float, default=0.85)
    parser.add_argument("--collapse-consecutive-iters", type=int, default=3)

    parser.add_argument(
        "--xml-path",
        type=str,
        default="mining_env/mining_information_xml/chilean_mine_geometry.xml",
    )
    parser.add_argument(
        "--tunnel-polygon-pkl",
        type=str,
        default="mining_env/mining_information_xml/meshes/tunnel_polygon.pkl",
    )

    parser.add_argument("--lidar-beams", type=int, default=16)
    parser.add_argument("--lidar-max-range", type=float, default=10.0)
    parser.add_argument("--lidar-noise", type=float, default=0.01)
    parser.add_argument("--lidar-dropout", type=float, default=0.0)

    parser.add_argument("--physics-dt", type=float, default=0.005)
    parser.add_argument("--control-dt", type=float, default=0.1)

    parser.add_argument("--step-exploration-gain", type=float, default=None)
    parser.add_argument("--revisit-penalty", type=float, default=None)
    parser.add_argument("--frontier-bonus-per-step", type=float, default=None)
    parser.add_argument("--alive-bonus-per-step", type=float, default=None)
    parser.add_argument("--wall-proximity-threshold-m", type=float, default=None)
    parser.add_argument("--wall-proximity-penalty-scale", type=float, default=None)

    parser.add_argument(
        "--action-safety-filter",
        dest="use_action_safety_filter",
        action="store_true",
    )
    parser.add_argument(
        "--no-action-safety-filter",
        dest="use_action_safety_filter",
        action="store_false",
    )
    parser.set_defaults(use_action_safety_filter=None)
    parser.add_argument("--safety-front-distance-m", type=float, default=None)
    parser.add_argument("--safety-hard-stop-distance-m", type=float, default=None)
    parser.add_argument("--safety-turn-gain", type=float, default=None)
    parser.add_argument("--safety-reverse-speed-mps", type=float, default=None)

    parser.add_argument("--local-minimap-side", type=int, default=None)
    parser.add_argument("--global-map-bins-x", type=int, default=None)
    parser.add_argument("--global-map-bins-y", type=int, default=None)

    parser.add_argument(
        "--include-global-map-memory",
        dest="include_global_map_memory",
        action="store_true",
    )
    parser.add_argument(
        "--no-include-global-map-memory",
        dest="include_global_map_memory",
        action="store_false",
    )
    parser.set_defaults(include_global_map_memory=None)

    parser.add_argument(
        "--persistent-navigation-memory",
        dest="persistent_navigation_memory",
        action="store_true",
    )
    parser.add_argument(
        "--no-persistent-navigation-memory",
        dest="persistent_navigation_memory",
        action="store_false",
    )
    parser.set_defaults(persistent_navigation_memory=None)

    parser.add_argument(
        "--enable-terrain",
        dest="terrain_enabled",
        action="store_true",
        help="Enable terrain-induced speed/noise modifiers (default from config).",
    )
    parser.add_argument(
        "--disable-terrain",
        dest="terrain_enabled",
        action="store_false",
        help="Disable terrain-induced speed/noise modifiers for flat kinematics.",
    )
    parser.set_defaults(terrain_enabled=None)

    parser.add_argument(
        "--enable-coverage-stop",
        dest="coverage_stop_enabled",
        action="store_true",
        help="Stop training when rolling exploration coverage reaches threshold.",
    )
    parser.add_argument(
        "--disable-coverage-stop",
        dest="coverage_stop_enabled",
        action="store_false",
        help="Disable rolling exploration coverage early-stop.",
    )
    parser.set_defaults(coverage_stop_enabled=True)
    parser.add_argument(
        "--coverage-stop-threshold",
        type=float,
        default=0.90,
        help="Early-stop threshold on rolling coverage mean (fraction in [0,1]).",
    )
    parser.add_argument(
        "--coverage-stop-window",
        type=int,
        default=100,
        help="Number of most recent episodes used for rolling coverage mean.",
    )

    return parser.parse_args()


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
        raise ValueError("--total-timesteps <= 0 disables timestep stop; set --total-episodes as a stop criterion")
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

    if args.train_batch_size < args.sgd_minibatch_size:
        raise ValueError("--train-batch-size must be >= --sgd-minibatch-size")
    if args.rollout_fragment_length < 32:
        raise ValueError("--rollout-fragment-length must be >= 32")
    if args.ray_object_store_mb < 128:
        raise ValueError("--ray-object-store-mb must be >= 128")

    # RLlib 2.9.x recurrent sampling can become unstable with
    # truncate_episodes (sporadic rewards/vf_preds off-by-one in GAE).
    # Force complete episodes for LSTM to avoid worker-side trajectory shape
    # corruption during long runs.
    if args.policy_model == "lstm" and args.batch_mode == "truncate_episodes":
        print(
            "INFO: For LSTM stability, overriding --batch-mode truncate_episodes "
            "to complete_episodes"
        )
        args.batch_mode = "complete_episodes"

    if args.clip_param <= 0.0 or args.clip_param >= 1.0:
        raise ValueError("--clip-param must be in (0, 1)")
    if args.entropy_coeff < 0.0:
        raise ValueError("--entropy-coeff must be >= 0")
    if args.vf_loss_coeff <= 0.0:
        raise ValueError("--vf-loss-coeff must be > 0")
    if args.grad_clip <= 0.0:
        raise ValueError("--grad-clip must be > 0")
    if args.kl_coeff < 0.0:
        raise ValueError("--kl-coeff must be >= 0")
    if args.kl_target <= 0.0:
        raise ValueError("--kl-target must be > 0")

    if args.collapse_warmup_iters < 1:
        raise ValueError("--collapse-warmup-iters must be >= 1")
    if args.collapse_min_best_coverage < 0.0 or args.collapse_min_best_coverage > 1.0:
        raise ValueError("--collapse-min-best-coverage must be in [0, 1]")
    if args.collapse_coverage_drop_ratio <= 0.0 or args.collapse_coverage_drop_ratio >= 1.0:
        raise ValueError("--collapse-coverage-drop-ratio must be in (0, 1)")
    if args.collapse_collision_threshold <= 0.0 or args.collapse_collision_threshold > 1.0:
        raise ValueError("--collapse-collision-threshold must be in (0, 1]")
    if args.collapse_consecutive_iters < 1:
        raise ValueError("--collapse-consecutive-iters must be >= 1")

    if args.step_exploration_gain is not None and args.step_exploration_gain < 0.0:
        raise ValueError("--step-exploration-gain must be >= 0")
    if args.wall_proximity_threshold_m is not None and args.wall_proximity_threshold_m <= 0.0:
        raise ValueError("--wall-proximity-threshold-m must be > 0")
    if args.wall_proximity_penalty_scale is not None and args.wall_proximity_penalty_scale < 0.0:
        raise ValueError("--wall-proximity-penalty-scale must be >= 0")
    if args.safety_front_distance_m is not None and args.safety_front_distance_m <= 0.0:
        raise ValueError("--safety-front-distance-m must be > 0")
    if args.safety_hard_stop_distance_m is not None and args.safety_hard_stop_distance_m <= 0.0:
        raise ValueError("--safety-hard-stop-distance-m must be > 0")
    if (
        args.safety_front_distance_m is not None
        and args.safety_hard_stop_distance_m is not None
        and args.safety_hard_stop_distance_m > args.safety_front_distance_m
    ):
        raise ValueError("--safety-hard-stop-distance-m must be <= --safety-front-distance-m")
    if args.safety_turn_gain is not None and args.safety_turn_gain < 0.0:
        raise ValueError("--safety-turn-gain must be >= 0")
    if args.safety_reverse_speed_mps is not None and args.safety_reverse_speed_mps < 0.0:
        raise ValueError("--safety-reverse-speed-mps must be >= 0")
    if args.local_minimap_side is not None:
        if args.local_minimap_side < 3 or (args.local_minimap_side % 2) == 0:
            raise ValueError("--local-minimap-side must be odd and >= 3")
    if args.global_map_bins_x is not None and args.global_map_bins_x < 1:
        raise ValueError("--global-map-bins-x must be >= 1")
    if args.global_map_bins_y is not None and args.global_map_bins_y < 1:
        raise ValueError("--global-map-bins-y must be >= 1")
    if args.active_map_fraction <= 0.0 or args.active_map_fraction > 1.0:
        raise ValueError("--active-map-fraction must be in (0, 1]")
    if args.coverage_target_fraction <= 0.0 or args.coverage_target_fraction > 1.0:
        raise ValueError("--coverage-target-fraction must be in (0, 1]")
    if args.coverage_stop_threshold <= 0.0 or args.coverage_stop_threshold > 1.0:
        raise ValueError("--coverage-stop-threshold must be in (0, 1]")
    if args.coverage_stop_window < 1:
        raise ValueError("--coverage-stop-window must be >= 1")

    return args


def env_config_from_args(args: argparse.Namespace) -> dict:
    cfg = {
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
        "seed": int(args.seed),
        "active_map_fraction": float(args.active_map_fraction),
        "coverage_target_fraction": float(args.coverage_target_fraction),
    }

    if args.terrain_enabled is not None:
        cfg["terrain_enabled"] = bool(args.terrain_enabled)

    if args.step_exploration_gain is not None:
        cfg["step_exploration_gain"] = float(args.step_exploration_gain)
    if args.revisit_penalty is not None:
        cfg["revisit_penalty"] = float(args.revisit_penalty)
    if args.frontier_bonus_per_step is not None:
        cfg["frontier_bonus_per_step"] = float(args.frontier_bonus_per_step)
    if args.alive_bonus_per_step is not None:
        cfg["alive_bonus_per_step"] = float(args.alive_bonus_per_step)
    if args.wall_proximity_threshold_m is not None:
        cfg["wall_proximity_threshold_m"] = float(args.wall_proximity_threshold_m)
    if args.wall_proximity_penalty_scale is not None:
        cfg["wall_proximity_penalty_scale"] = float(args.wall_proximity_penalty_scale)
    if args.use_action_safety_filter is not None:
        cfg["use_action_safety_filter"] = bool(args.use_action_safety_filter)
    if args.safety_front_distance_m is not None:
        cfg["safety_front_distance_m"] = float(args.safety_front_distance_m)
    if args.safety_hard_stop_distance_m is not None:
        cfg["safety_hard_stop_distance_m"] = float(args.safety_hard_stop_distance_m)
    if args.safety_turn_gain is not None:
        cfg["safety_turn_gain"] = float(args.safety_turn_gain)
    if args.safety_reverse_speed_mps is not None:
        cfg["safety_reverse_speed_mps"] = float(args.safety_reverse_speed_mps)

    if args.local_minimap_side is not None:
        cfg["local_minimap_side"] = int(args.local_minimap_side)
    if args.global_map_bins_x is not None:
        cfg["global_map_bins_x"] = int(args.global_map_bins_x)
    if args.global_map_bins_y is not None:
        cfg["global_map_bins_y"] = int(args.global_map_bins_y)
    if args.include_global_map_memory is not None:
        cfg["include_global_map_memory"] = bool(args.include_global_map_memory)
    if args.persistent_navigation_memory is not None:
        cfg["persistent_navigation_memory"] = bool(args.persistent_navigation_memory)

    return cfg


def build_env_config(cfg_dict: dict) -> EnvConfig:
    cfg = EnvConfig(num_agents=1, max_steps=int(cfg_dict.get("max_steps", 6000)))

    def _resolve(path_like: str | Path) -> Path:
        path = Path(path_like)
        if path.is_absolute():
            return path

        direct = REPO_ROOT / path
        if direct.exists():
            return direct

        basename = path.name
        fallback_candidates = [
            REPO_ROOT / "mining_env" / "mining_information_xml" / basename,
            REPO_ROOT / "mining_env" / "mining_information_xml" / "meshes" / basename,
        ]
        for candidate in fallback_candidates:
            if candidate.exists():
                return candidate

        return direct

    cfg.xml_path = _resolve(cfg_dict.get("xml_path", cfg.xml_path))
    cfg.tunnel_polygon_pkl = _resolve(cfg_dict.get("tunnel_polygon_pkl", cfg.tunnel_polygon_pkl))

    cfg.physics_dt_s = float(cfg_dict.get("physics_dt_s", cfg.physics_dt_s))
    cfg.control_dt_s = float(cfg_dict.get("control_dt_s", cfg.control_dt_s))

    cfg.spawn = replace(cfg.spawn, spawn_mode=str(cfg_dict.get("spawn_mode", cfg.spawn.spawn_mode)))
    if "active_map_fraction" in cfg_dict:
        cfg.spawn = replace(cfg.spawn, active_map_fraction=float(cfg_dict["active_map_fraction"]))

    cfg.lidar = replace(
        cfg.lidar,
        n_beams=int(cfg_dict.get("lidar_beams", cfg.lidar.n_beams)),
        max_range_m=float(cfg_dict.get("lidar_max_range_m", cfg.lidar.max_range_m)),
        noise_sigma_m=float(cfg_dict.get("lidar_noise_sigma_m", cfg.lidar.noise_sigma_m)),
        dropout_prob_per_scan=float(cfg_dict.get("lidar_dropout_prob", cfg.lidar.dropout_prob_per_scan)),
    )

    if "terrain_enabled" in cfg_dict:
        cfg.terrain = replace(cfg.terrain, enabled=bool(cfg_dict["terrain_enabled"]))

    expl_updates: dict[str, Any] = {}
    if "step_exploration_gain" in cfg_dict:
        expl_updates["step_exploration_gain"] = float(cfg_dict["step_exploration_gain"])
    if "revisit_penalty" in cfg_dict:
        expl_updates["revisit_penalty"] = float(cfg_dict["revisit_penalty"])
    if "frontier_bonus_per_step" in cfg_dict:
        expl_updates["frontier_bonus_per_step"] = float(cfg_dict["frontier_bonus_per_step"])
    if "alive_bonus_per_step" in cfg_dict:
        expl_updates["alive_bonus_per_step"] = float(cfg_dict["alive_bonus_per_step"])
    if "wall_proximity_threshold_m" in cfg_dict:
        expl_updates["wall_proximity_threshold_m"] = float(cfg_dict["wall_proximity_threshold_m"])
    if "wall_proximity_penalty_scale" in cfg_dict:
        expl_updates["wall_proximity_penalty_scale"] = float(cfg_dict["wall_proximity_penalty_scale"])
    if "use_action_safety_filter" in cfg_dict:
        expl_updates["use_action_safety_filter"] = bool(cfg_dict["use_action_safety_filter"])
    if "safety_front_distance_m" in cfg_dict:
        expl_updates["safety_front_distance_m"] = float(cfg_dict["safety_front_distance_m"])
    if "safety_hard_stop_distance_m" in cfg_dict:
        expl_updates["safety_hard_stop_distance_m"] = float(cfg_dict["safety_hard_stop_distance_m"])
    if "safety_turn_gain" in cfg_dict:
        expl_updates["safety_turn_gain"] = float(cfg_dict["safety_turn_gain"])
    if "safety_reverse_speed_mps" in cfg_dict:
        expl_updates["safety_reverse_speed_mps"] = float(cfg_dict["safety_reverse_speed_mps"])
    if "local_minimap_side" in cfg_dict:
        expl_updates["local_minimap_side"] = int(cfg_dict["local_minimap_side"])
    if "global_map_bins_x" in cfg_dict:
        expl_updates["global_map_bins_x"] = int(cfg_dict["global_map_bins_x"])
    if "global_map_bins_y" in cfg_dict:
        expl_updates["global_map_bins_y"] = int(cfg_dict["global_map_bins_y"])
    if "include_global_map_memory" in cfg_dict:
        expl_updates["include_global_map_memory"] = bool(cfg_dict["include_global_map_memory"])
    if "persistent_navigation_memory" in cfg_dict:
        expl_updates["persistent_navigation_memory"] = bool(cfg_dict["persistent_navigation_memory"])
    if "coverage_target_fraction" in cfg_dict:
        expl_updates["coverage_target_fraction"] = float(cfg_dict["coverage_target_fraction"])

    if expl_updates:
        cfg.expl = replace(cfg.expl, **expl_updates)

    return cfg


def env_creator(env_config: dict):
    cfg = build_env_config(env_config)
    return SingleAgentMiningEnv(cfg)


def _set_algo_max_steps(algo: Any, new_max_steps: int) -> None:
    """Broadcast a new episode step budget to all active env replicas."""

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


def _flatten_for_csv(prefix: str, value: Any, out: dict[str, Any]) -> None:
    """Flatten nested dicts so summary can be exported as key/value CSV."""
    if isinstance(value, dict):
        for k, v in value.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            _flatten_for_csv(key, v, out)
        return

    if isinstance(value, (list, tuple)):
        out[prefix] = json.dumps(value)
        return

    out[prefix] = value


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
    ax.text(
        0.98,
        0.03,
        summary_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "gray"},
    )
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
    ax.text(
        0.98,
        0.03,
        summary_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "gray"},
    )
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
        ax.text(
            0.98,
            0.03,
            summary_text,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "gray"},
        )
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
        ax.text(
            0.98,
            0.03,
            summary_text,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "gray"},
        )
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
        ax.text(
            0.98,
            0.03,
            summary_text,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "gray"},
        )
        fig.tight_layout()
        fig.savefig(plot_dir / "new_cells_vs_episodes.png")
        plt.close(fig)


def _save_checkpoint_dir(algo: Any, ckpt_dir: Path, tag: str) -> Path:
    """Save checkpoint into an immutable tagged directory and return that path."""
    target_dir = ckpt_dir / tag
    target_dir.mkdir(parents=True, exist_ok=True)
    algo.save(checkpoint_dir=str(target_dir))
    return target_dir


def _cleanup_old_checkpoints(
    ckpt_dir: Path,
    keep_latest: int,
    protected_dirs: list[Path] | None = None,
) -> None:
    import shutil as sh

    ckpt_dirs = sorted(
        [
            d
            for d in ckpt_dir.iterdir()
            if d.is_dir()
            and (
                d.name.startswith("checkpoint_")
                or (d / "rllib_checkpoint.json").exists()
                or (d / "algorithm_state.pkl").exists()
            )
        ],
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )

    # Some RLlib builds save directly into ckpt_dir without checkpoint_* subdirs.
    if not ckpt_dirs:
        return

    keep: set[Path] = {d.resolve() for d in ckpt_dirs[: max(0, int(keep_latest))]}
    if protected_dirs:
        keep.update(d.resolve() for d in protected_dirs)

    for old_ckpt in ckpt_dirs:
        if old_ckpt.resolve() in keep:
            continue
        sh.rmtree(old_ckpt, ignore_errors=True)


def _summary_box(
    title: str,
    episode: int,
    coverage_now: float,
    collision_rate_now: float,
) -> str:
    coverage_now_pct = 100.0 * coverage_now if math.isfinite(coverage_now) else float("nan")
    lines = [
        title,
        f"episode                  : {episode}",
        f"coverage_percentage      : {_fmt_float(coverage_now_pct, 2)}%",
        f"collision_rate_mean      : {_fmt_float(collision_rate_now, 3)}",
    ]
    width = max(len(line) for line in lines) + 2
    top = "+" + "-" * width + "+"
    body = ["| " + line.ljust(width - 1) + "|" for line in lines]
    return "\n".join([top, *body, top])


def _fmt_float(value: float, decimals: int = 3) -> str:
    if not math.isfinite(value):
        return "nan"
    return f"{value:.{decimals}f}"


def _safe_weighted_mean(weighted_sum: float, count: int) -> float:
    return float(weighted_sum / count) if count > 0 else float("nan")


def _extract_hist_metric_values(hist_stats: dict[str, Any], metric_name: str) -> list[float]:
    """Extract per-episode metric samples from RLlib hist_stats.

    RLlib key names can vary across versions (for example
    "custom_metrics/coverage_fraction"), so probe common keys first, then fall
    back to a substring scan.
    """

    preferred_keys = [
        f"custom_metrics/{metric_name}",
        metric_name,
        f"custom_metrics/{metric_name}_mean",
        f"{metric_name}_mean",
    ]

    for key in preferred_keys:
        values = hist_stats.get(key)
        if not isinstance(values, (list, tuple)):
            continue
        parsed = [
            float(v)
            for v in values
            if isinstance(v, (int, float)) and math.isfinite(float(v))
        ]
        if parsed:
            return parsed

    metric_name_l = metric_name.lower()
    for key, values in hist_stats.items():
        if not isinstance(values, (list, tuple)):
            continue
        if metric_name_l not in str(key).lower():
            continue
        parsed = [
            float(v)
            for v in values
            if isinstance(v, (int, float)) and math.isfinite(float(v))
        ]
        if parsed:
            return parsed

    return []


def _block_summary_box(
    block_start_episode: int,
    block_end_episode: int,
    avg_coverage: float,
    avg_collision_rate: float,
) -> str:
    avg_coverage_pct = 100.0 * avg_coverage if math.isfinite(avg_coverage) else float("nan")
    if block_end_episode >= block_start_episode:
        episode_span = f"{block_start_episode}-{block_end_episode}"
    else:
        episode_span = "none"
    lines = [
        "Episode Block Summary",
        f"episode_range             : {episode_span}",
        f"coverage_percentage       : {_fmt_float(avg_coverage_pct, 2)}%",
        f"collision_rate_mean       : {avg_collision_rate:.3f}",
    ]
    width = max(len(line) for line in lines) + 2
    top = "+" + "-" * width + "+"
    body = ["| " + line.ljust(width - 1) + "|" for line in lines]
    return "\n".join([top, *body, top])


def main() -> None:
    args = apply_mode_defaults(parse_args())

    if not bool(args.allow_concurrent_runs):
        _acquire_single_run_lock(Path("/tmp/mining_env_train.lock"))

    # ============ DISK SPACE PRECHECK ============
    import shutil
    stat = shutil.disk_usage(Path.cwd())
    free_gb = stat.free / (1024**3)

    if args.mode == "full" and free_gb < 50:
        print("=" * 90)
        print(f"WARNING: Only {free_gb:.1f} GB disk space available")
        print(f"Full mode (120M timesteps) may need 50+ GB in checkpoints")
        print(f"Run will use aggressive checkpoint cleanup (keep 2 most recent only)")
        print("=" * 90)
    elif args.mode == "rapid" and free_gb < 1:
        raise RuntimeError(f"Insufficient disk space: {free_gb:.1f} GB. Need at least 1 GB for rapid mode.")

    run_root = Path(args.run_dir)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = run_root / f"ppo_explore_{stamp}"
    ckpt_dir = run_dir / "checkpoints"
    plot_dir = run_dir / "plots"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    env_name = "MiningSingleAgentExplore-v0"
    register_env(env_name, env_creator)

    cfg_dict = env_config_from_args(args)
    resolved_cfg = build_env_config(cfg_dict)

    config_snapshot = {
        "mode": args.mode,
        "seed": int(args.seed),
        "env_config": cfg_dict,
        "terrain_spec": {
            "enabled": bool(getattr(resolved_cfg.terrain, "enabled", True)),
        },
        "exploration_spec": {
            "cell_size_m": getattr(resolved_cfg.expl, "cell_size_m", None),
            "coverage_target_fraction": getattr(resolved_cfg.expl, "coverage_target_fraction", None),
            "step_exploration_gain": getattr(resolved_cfg.expl, "step_exploration_gain", None),
            "revisit_penalty": getattr(resolved_cfg.expl, "revisit_penalty", None),
            "wall_proximity_threshold_m": getattr(resolved_cfg.expl, "wall_proximity_threshold_m", None),
            "wall_proximity_penalty_scale": getattr(resolved_cfg.expl, "wall_proximity_penalty_scale", None),
            "use_action_safety_filter": getattr(resolved_cfg.expl, "use_action_safety_filter", None),
            "safety_front_distance_m": getattr(resolved_cfg.expl, "safety_front_distance_m", None),
            "safety_hard_stop_distance_m": getattr(resolved_cfg.expl, "safety_hard_stop_distance_m", None),
            "safety_turn_gain": getattr(resolved_cfg.expl, "safety_turn_gain", None),
            "safety_reverse_speed_mps": getattr(resolved_cfg.expl, "safety_reverse_speed_mps", None),
            "milestone_05": getattr(resolved_cfg.expl, "milestone_05", None),
            "milestone_10": getattr(resolved_cfg.expl, "milestone_10", None),
            "milestone_15": getattr(resolved_cfg.expl, "milestone_15", None),
            "milestone_20": getattr(resolved_cfg.expl, "milestone_20", None),
            "milestone_25": getattr(resolved_cfg.expl, "milestone_25", None),
            "milestone_50": getattr(resolved_cfg.expl, "milestone_50", None),
            "milestone_75": getattr(resolved_cfg.expl, "milestone_75", None),
            "collision_penalty": getattr(resolved_cfg.expl, "collision_penalty", None),
            "collision_terminal": getattr(resolved_cfg.expl, "collision_terminal", None),
            "frontier_bonus_per_step": getattr(resolved_cfg.expl, "frontier_bonus_per_step", None),
            "alive_bonus_per_step": getattr(resolved_cfg.expl, "alive_bonus_per_step", None),
            "local_minimap_side": getattr(resolved_cfg.expl, "local_minimap_side", None),
            "global_map_bins_x": getattr(resolved_cfg.expl, "global_map_bins_x", None),
            "global_map_bins_y": getattr(resolved_cfg.expl, "global_map_bins_y", None),
            "include_global_map_memory": getattr(resolved_cfg.expl, "include_global_map_memory", None),
            "persistent_navigation_memory": getattr(resolved_cfg.expl, "persistent_navigation_memory", None),
            "region_a_spawn_x": getattr(resolved_cfg.expl, "region_a_spawn_x", None),
            "region_a_spawn_y": getattr(resolved_cfg.expl, "region_a_spawn_y", None),
        },
        "model": {
            "policy_model": args.policy_model,
            "use_lstm": bool(args.policy_model == "lstm"),
            "lstm_cell_size": int(args.lstm_cell_size),
            "max_seq_len": int(args.max_seq_len),
        },
        "train": {
            "train_batch_size": int(args.train_batch_size),
            "sgd_minibatch_size": int(args.sgd_minibatch_size),
            "num_sgd_iter": int(args.num_sgd_iter),
            "rollout_fragment_length": int(args.rollout_fragment_length),
            "batch_mode": str(args.batch_mode),
            "gamma": 0.99,
            "lambda": 0.95,
            "clip_param": float(args.clip_param),
            "entropy_coeff": float(args.entropy_coeff),
            "vf_loss_coeff": float(args.vf_loss_coeff),
            "grad_clip": float(args.grad_clip),
            "kl_coeff": float(args.kl_coeff),
            "kl_target": float(args.kl_target),
            "lr": float(args.lr),
            "num_workers": int(args.num_workers),
            "num_envs_per_worker": int(args.num_envs_per_worker),
            "torch_num_threads": int(args.torch_num_threads),
            "worker_blas_threads": int(args.worker_blas_threads),
            "ray_object_store_mb": int(args.ray_object_store_mb),
            "collapse_recovery": bool(args.collapse_recovery),
            "collapse_warmup_iters": int(args.collapse_warmup_iters),
            "collapse_min_best_coverage": float(args.collapse_min_best_coverage),
            "collapse_coverage_drop_ratio": float(args.collapse_coverage_drop_ratio),
            "collapse_collision_threshold": float(args.collapse_collision_threshold),
            "collapse_consecutive_iters": int(args.collapse_consecutive_iters),
            "coverage_stop_enabled": bool(args.coverage_stop_enabled),
            "coverage_stop_threshold": float(args.coverage_stop_threshold),
            "coverage_stop_window": int(args.coverage_stop_window),
        },
        "artifacts": {
            "xml_path": str(resolved_cfg.xml_path),
            "tunnel_polygon_pkl": str(resolved_cfg.tunnel_polygon_pkl),
            "tunnel_polygon_sha256": _sha256_file(Path(resolved_cfg.tunnel_polygon_pkl)),
        },
    }

    with open(run_dir / "config_snapshot.json", "w", encoding="utf-8") as f:
        json.dump(config_snapshot, f, indent=2)

    print("=" * 90)
    print("RLlib PPO Exploration Training")
    print("=" * 90)
    print(f"Run dir                  : {run_dir}")
    print(f"Mode                     : {args.mode}")
    if args.total_timesteps is None:
        print(f"Stop criterion           : episodes_total >= {args.total_episodes}")
    elif args.total_episodes is None:
        print(f"Stop criterion           : timesteps_total >= {args.total_timesteps}")
    else:
        print(
            "Stop criterion           : "
            f"episodes_total >= {args.total_episodes} OR timesteps_total >= {args.total_timesteps}"
        )
    print(f"Max steps/episode        : {args.max_steps}")
    print(f"Spawn mode               : {args.spawn_mode}")
    print(f"Active map fraction      : {100.0 * resolved_cfg.spawn.active_map_fraction:.1f}%")
    print(
        "Coverage target          : "
        f"{100.0 * resolved_cfg.expl.coverage_target_fraction:.1f}% map == 100% normalized coverage"
    )
    print(f"Terrain effects          : {'ENABLED' if resolved_cfg.terrain.enabled else 'DISABLED'}")
    print(f"LiDAR                    : {args.lidar_beams} beams, {args.lidar_max_range} m")
    print(f"Workers                  : {args.num_workers}")
    print(f"Envs/worker              : {args.num_envs_per_worker}")
    print(f"Train batch              : {args.train_batch_size}")
    print(f"Minibatch                : {args.sgd_minibatch_size}")
    print(f"Rollout fragment         : {args.rollout_fragment_length}")
    print(
        "Local/Global map memory  : "
        f"{resolved_cfg.expl.local_minimap_side}x{resolved_cfg.expl.local_minimap_side} / "
        f"{resolved_cfg.expl.global_map_bins_x}x{resolved_cfg.expl.global_map_bins_y}"
    )
    print(f"Persistent nav memory    : {bool(resolved_cfg.expl.persistent_navigation_memory)}")
    print(
        "Revisit/frontier shaping : "
        f"{resolved_cfg.expl.revisit_penalty} / {resolved_cfg.expl.frontier_bonus_per_step}"
    )
    print(
        "Wall proximity shaping   : "
        f"th={resolved_cfg.expl.wall_proximity_threshold_m}m, "
        f"scale={resolved_cfg.expl.wall_proximity_penalty_scale}"
    )
    print(
        "Action safety filter     : "
        f"enabled={bool(resolved_cfg.expl.use_action_safety_filter)}, "
        f"front={resolved_cfg.expl.safety_front_distance_m}m, "
        f"hard={resolved_cfg.expl.safety_hard_stop_distance_m}m, "
        f"turn_gain={resolved_cfg.expl.safety_turn_gain}, "
        f"reverse={resolved_cfg.expl.safety_reverse_speed_mps}mps"
    )
    print(f"Batch mode               : {args.batch_mode}")
    print(f"Policy model             : {args.policy_model}")
    print(f"LR / clip                : {args.lr} / {args.clip_param}")
    print(f"Entropy / KL target      : {args.entropy_coeff} / {args.kl_target}")
    print(f"Torch threads (driver)   : {args.torch_num_threads}")
    print(f"BLAS threads (worker)    : {args.worker_blas_threads}")
    print(f"Ray object store (MB)    : {args.ray_object_store_mb}")
    print(
        "Coverage early stop      : "
        f"{'ON' if args.coverage_stop_enabled else 'OFF'} "
        f"(threshold={args.coverage_stop_threshold:.2f}, window={args.coverage_stop_window})"
    )
    print(f"Collapse recovery        : {'ON' if args.collapse_recovery else 'OFF'}")
    if args.collapse_recovery:
        print(
            "Recovery trigger         : "
            f"iter>={args.collapse_warmup_iters}, "
            f"coverage <= best*(1-{args.collapse_coverage_drop_ratio:.2f}), "
            f"collision>={args.collapse_collision_threshold:.2f} "
            f"for {args.collapse_consecutive_iters} consecutive iters"
        )
    print(f"Summary print interval   : every {args.print_every_iters} episodes")
    print(f"Plot save interval       : every {args.plot_every_iters} episodes")
    print(f"Summary window           : {args.summary_window} episodes (rolling)")
    print(f"Block summary interval   : every {args.block_summary_iters} episodes")
    print("Progress log             : episode-based")
    if args.adaptive_max_steps:
        print(
            "Adaptive max-steps       : "
            f"ON (threshold={args.adaptive_max_steps_threshold:.2f}, "
            f"scale={args.adaptive_max_steps_scale:.2f}, "
            f"ceiling={args.adaptive_max_steps_ceiling}, "
            f"cooldown_iterations={args.adaptive_max_steps_cooldown_iters})"
        )
    else:
        print("Adaptive max-steps       : OFF")
    print("=" * 90)

    ray_temp_dir = (
        Path(args.ray_temp_dir)
        if args.ray_temp_dir is not None
        else (Path.home() / "raytmp")
    ).resolve()
    ray_temp_dir.mkdir(parents=True, exist_ok=True)
    print(f"Ray temp dir             : {ray_temp_dir}")
    print(f"Ray packaged module      : {REPO_ROOT / 'mining_env'}")

    # Keep BLAS thread counts bounded per process to avoid oversubscription.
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
        print(f"WARNING: Unable to set torch thread limits cleanly: {exc}")

    ray.init(
        ignore_reinit_error=True,
        include_dashboard=False,
        _temp_dir=str(ray_temp_dir),
        num_cpus=max(1, int(args.num_workers) + 1),
        object_store_memory=max(128, int(args.ray_object_store_mb)) * 1024 * 1024,
        runtime_env=_build_ray_runtime_env(args.worker_blas_threads),
    )

    model_cfg: dict[str, Any] = {
        "fcnet_hiddens": [256, 256],
        "fcnet_activation": "relu",
    }
    if args.policy_model == "lstm":
        model_cfg.update(
            {
                "use_lstm": True,
                "lstm_cell_size": int(args.lstm_cell_size),
                "max_seq_len": int(args.max_seq_len),
            }
        )
    else:
        model_cfg["use_lstm"] = False

    training_kwargs: dict[str, Any] = {
        "train_batch_size": args.train_batch_size,
        "sgd_minibatch_size": args.sgd_minibatch_size,
        "num_sgd_iter": args.num_sgd_iter,
        "lr": args.lr,
        "gamma": 0.99,
        "lambda_": 0.95,
        "clip_param": args.clip_param,
        "entropy_coeff": args.entropy_coeff,
        "vf_loss_coeff": args.vf_loss_coeff,
        "grad_clip": args.grad_clip,
        "kl_coeff": args.kl_coeff,
        "kl_target": args.kl_target,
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
            rollout_fragment_length=max(32, int(args.rollout_fragment_length)),
            batch_mode=str(args.batch_mode),
        )
        .training(**training_kwargs)
        .callbacks(MiningPPOCallbacks)
        .debugging(seed=args.seed, log_level="WARN")
    )

    algo = algo_cfg.build()
    print("[status] PPO algorithm built. Entering training loop...", flush=True)

    history: list[dict] = []
    reward_window: deque[float] = deque(maxlen=args.summary_window)
    len_window: deque[float] = deque(maxlen=args.summary_window)
    coverage_window: deque[float] = deque(maxlen=max(1, int(args.coverage_stop_window)))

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
    block_coverage_count = 0
    block_collision_rate_count = 0

    best_coverage = -math.inf
    best_coverage_iter = 0
    best_coverage_ckpt_path: str | None = None
    best_coverage_ckpt_dir: Path | None = None
    collapse_bad_iters = 0
    recovery_events = 0
    stop_reason = "not_set"

    try:
        while True:
            if args.total_timesteps is not None and timesteps >= args.total_timesteps:
                stop_reason = f"timesteps_total >= {int(args.total_timesteps)}"
                break
            if args.total_episodes is not None and episodes_total >= args.total_episodes:
                stop_reason = f"episodes_total >= {int(args.total_episodes)}"
                break

            iter_idx += 1
            iter_log_due = (iter_idx == 1) or (iter_idx % max(1, int(args.iter_log_every_iters)) == 0)
            if iter_log_due:
                print(
                    f"[iter {iter_idx}] train() start: episodes_total={episodes_total}, timesteps_total={timesteps}",
                    flush=True,
                )
            iter_t0 = time.time()
            result = algo.train()
            iter_wall_s = max(time.time() - iter_t0, 1e-9)

            timesteps = int(result.get("timesteps_total", timesteps))
            episodes_total = int(result.get("episodes_total", episodes_total))
            episodes_this_iter = int(result.get("episodes_this_iter", 0))
            delta_timesteps = max(0, timesteps - prev_timesteps)
            steps_per_sec = float(delta_timesteps / iter_wall_s)
            prev_timesteps = timesteps

            if iter_log_due:
                print(
                    f"[iter {iter_idx}] train() done: episodes_this_iter={episodes_this_iter}, "
                    f"episodes_total={episodes_total}, timesteps_total={timesteps}, "
                    f"iter_wall_s={_fmt_float(iter_wall_s, 2)}s, steps_per_sec={_fmt_float(steps_per_sec, 1)}",
                    flush=True,
                )

            ep_reward_mean = float(result.get("episode_reward_mean", float("nan")))
            ep_len_mean = float(result.get("episode_len_mean", float("nan")))
            custom_metrics = result.get("custom_metrics", {})
            coverage_fraction_mean = float(custom_metrics.get("coverage_fraction_mean", float("nan")))
            collision_rate_mean = float(custom_metrics.get("collision_rate_mean", float("nan")))
            new_cells_total_mean = float(custom_metrics.get("new_cells_total_mean", float("nan")))
            collision_steps_mean = float(custom_metrics.get("collision_steps_mean", float("nan")))
            budget_utilization_mean = float(custom_metrics.get("budget_utilization_mean", float("nan")))
            milestone_75_rate_mean = float(custom_metrics.get("milestone_75_rate_mean", float("nan")))
            minimap_mean = float(custom_metrics.get("minimap_mean_mean", float("nan")))
            local_minimap_mean = float(custom_metrics.get("local_minimap_mean_mean", float("nan")))
            global_map_mean = float(custom_metrics.get("global_map_mean_mean", float("nan")))
            nav_memory_fraction_mean = float(custom_metrics.get("nav_memory_fraction_mean", float("nan")))
            safety_front_min_m_mean = float(custom_metrics.get("safety_front_min_m_mean", float("nan")))
            safety_filter_applied_rate_mean = float(
                custom_metrics.get("safety_filter_applied_rate_mean", float("nan"))
            )
            frontier_alignment_mean = float(custom_metrics.get("frontier_alignment_mean", float("nan")))

            if ep_reward_mean > best_reward:
                best_reward = ep_reward_mean

            new_best_coverage = False
            if math.isfinite(coverage_fraction_mean) and coverage_fraction_mean > best_coverage:
                best_coverage = coverage_fraction_mean
                best_coverage_iter = iter_idx
                new_best_coverage = True

            hist_stats = result.get("hist_stats", {})
            hist_rewards = list(hist_stats.get("episode_reward", []))
            hist_lens = list(hist_stats.get("episode_lengths", []))
            hist_coverages = _extract_hist_metric_values(hist_stats, "coverage_fraction")

            if episodes_this_iter > 0:
                if hist_rewards:
                    new_rewards = (
                        hist_rewards[-episodes_this_iter:]
                        if len(hist_rewards) >= episodes_this_iter
                        else hist_rewards
                    )
                    new_lens = (
                        hist_lens[-episodes_this_iter:]
                        if len(hist_lens) >= episodes_this_iter
                        else hist_lens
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

                if hist_coverages:
                    new_coverages = (
                        hist_coverages[-episodes_this_iter:]
                        if len(hist_coverages) >= episodes_this_iter
                        else hist_coverages
                    )
                    if len(new_coverages) < episodes_this_iter and math.isfinite(coverage_fraction_mean):
                        new_coverages = new_coverages + [float(coverage_fraction_mean)] * (
                            episodes_this_iter - len(new_coverages)
                        )
                else:
                    if math.isfinite(coverage_fraction_mean):
                        new_coverages = [float(coverage_fraction_mean)] * episodes_this_iter
                    else:
                        new_coverages = []

                for r in new_rewards:
                    reward_window.append(float(r))
                for l in new_lens:
                    len_window.append(float(l))
                for c in new_coverages:
                    coverage_window.append(float(c))

            seconds_per_completed_episode = (
                float(iter_wall_s / episodes_this_iter) if episodes_this_iter > 0 else float("nan")
            )

            if episodes_this_iter > 0:
                if math.isfinite(coverage_fraction_mean):
                    block_coverage_sum += coverage_fraction_mean * episodes_this_iter
                    block_coverage_count += episodes_this_iter
                if math.isfinite(collision_rate_mean):
                    block_collision_rate_sum += collision_rate_mean * episodes_this_iter
                    block_collision_rate_count += episodes_this_iter

                block_episode_count += episodes_this_iter

                if block_episode_count >= block_size:
                    block_end_episode = block_start_episode + block_episode_count - 1

                    print(
                        _block_summary_box(
                            block_start_episode=block_start_episode,
                            block_end_episode=block_end_episode,
                            avg_coverage=_safe_weighted_mean(block_coverage_sum, block_coverage_count),
                            avg_collision_rate=_safe_weighted_mean(block_collision_rate_sum, block_collision_rate_count),
                        )
                    )

                    block_start_episode = episodes_total + 1
                    block_episode_count = 0
                    block_coverage_sum = 0.0
                    block_collision_rate_sum = 0.0
                    block_coverage_count = 0
                    block_collision_rate_count = 0

            avg_reward_100 = float(sum(reward_window) / len(reward_window)) if reward_window else float("nan")
            avg_len_100 = float(sum(len_window) / len(len_window)) if len_window else float("nan")
            avg_coverage_rolling = (
                float(sum(coverage_window) / len(coverage_window)) if coverage_window else float("nan")
            )
            coverage_stop_triggered = bool(
                bool(args.coverage_stop_enabled)
                and len(coverage_window) >= int(args.coverage_stop_window)
                and math.isfinite(avg_coverage_rolling)
                and avg_coverage_rolling >= float(args.coverage_stop_threshold)
            )

            row = {
                "iter": iter_idx,
                "timesteps_total": timesteps,
                "episodes_total": episodes_total,
                "episodes_this_iter": episodes_this_iter,
                "episode_reward_mean": ep_reward_mean,
                "episode_len_mean": ep_len_mean,
                "coverage_fraction_mean": coverage_fraction_mean,
                "collision_rate_mean": collision_rate_mean,
                "new_cells_total_mean": new_cells_total_mean,
                "collision_steps_mean": collision_steps_mean,
                "budget_utilization_mean": budget_utilization_mean,
                "milestone_75_rate_mean": milestone_75_rate_mean,
                "minimap_mean": minimap_mean,
                "local_minimap_mean": local_minimap_mean,
                "global_map_mean": global_map_mean,
                "nav_memory_fraction_mean": nav_memory_fraction_mean,
                "safety_front_min_m_mean": safety_front_min_m_mean,
                "safety_filter_applied_rate_mean": safety_filter_applied_rate_mean,
                "frontier_alignment_mean": frontier_alignment_mean,
                "best_episode_reward_mean": best_reward,
                "avg_reward_last_window": avg_reward_100,
                "avg_len_last_window": avg_len_100,
                "avg_coverage_last_window": avg_coverage_rolling,
                "coverage_window_count": len(coverage_window),
                "coverage_stop_threshold": float(args.coverage_stop_threshold),
                "coverage_stop_triggered": coverage_stop_triggered,
                "iter_wall_s": iter_wall_s,
                "steps_per_sec": steps_per_sec,
                "best_coverage_fraction": best_coverage if math.isfinite(best_coverage) else float("nan"),
                "best_coverage_iter": int(best_coverage_iter),
                "recovery_action": "none",
                "recovery_triggered": False,
            }

            if new_best_coverage and episodes_this_iter > 0:
                best_coverage_ckpt_dir = _save_checkpoint_dir(
                    algo,
                    ckpt_dir,
                    tag=f"best_cov_iter_{iter_idx:06d}",
                )
                best_coverage_ckpt_path = str(best_coverage_ckpt_dir)
                cov_pct = 100.0 * best_coverage
                print(
                    f"[iter {iter_idx}] best coverage updated: {_fmt_float(cov_pct, 2)}% "
                    f"(checkpoint: {best_coverage_ckpt_path})"
                )
                _cleanup_old_checkpoints(
                    ckpt_dir,
                    keep_latest=2,
                    protected_dirs=[best_coverage_ckpt_dir],
                )

            if args.collapse_recovery:
                enough_history = iter_idx >= int(args.collapse_warmup_iters)
                has_reference = best_coverage >= float(args.collapse_min_best_coverage)
                coverage_collapsed = (
                    math.isfinite(coverage_fraction_mean)
                    and has_reference
                    and coverage_fraction_mean <= (1.0 - float(args.collapse_coverage_drop_ratio)) * best_coverage
                )
                collision_spiked = (
                    math.isfinite(collision_rate_mean)
                    and collision_rate_mean >= float(args.collapse_collision_threshold)
                )

                if enough_history and coverage_collapsed and collision_spiked:
                    collapse_bad_iters += 1
                else:
                    collapse_bad_iters = 0

                should_recover = (
                    collapse_bad_iters >= int(args.collapse_consecutive_iters)
                    and best_coverage_ckpt_path is not None
                    and best_coverage_iter < iter_idx
                )
                if should_recover:
                    restore_path = str(best_coverage_ckpt_path)
                    # Rebuild algorithm instead of in-place restore so rollout
                    # workers and episode buffers are reset cleanly.
                    algo.stop()
                    algo = algo_cfg.build()
                    algo.restore(restore_path)
                    _set_algo_max_steps(algo, current_max_steps)
                    recovery_events += 1
                    row["recovery_action"] = "restore_best_coverage_checkpoint"
                    row["recovery_triggered"] = True
                    row["recovery_from_iter"] = int(best_coverage_iter)
                    row["recovery_checkpoint"] = restore_path
                    print(
                        f"[iter {iter_idx}] collapse guard restored checkpoint from iter {best_coverage_iter} "
                        f"(best_coverage={_fmt_float(100.0 * best_coverage, 2)}%)"
                    )
                    collapse_bad_iters = 0

            history.append(row)

            if episodes_this_iter > 0:
                cov_pct = 100.0 * coverage_fraction_mean if math.isfinite(coverage_fraction_mean) else float("nan")
                print(
                    f"[episode {episodes_total}] "
                    f"coverage={_fmt_float(cov_pct, 2)}% "
                    f"collision={_fmt_float(collision_rate_mean, 3)}"
                )

            if coverage_stop_triggered:
                stop_reason = (
                    "rolling coverage target reached: "
                    f"mean_last_{int(args.coverage_stop_window)}="
                    f"{_fmt_float(avg_coverage_rolling, 3)} >= {float(args.coverage_stop_threshold):.3f}"
                )
                print(
                    "Early-stop triggered: "
                    f"rolling coverage mean over last {int(args.coverage_stop_window)} episodes is "
                    f"{_fmt_float(avg_coverage_rolling, 3)} "
                    f"(threshold {float(args.coverage_stop_threshold):.3f})"
                )
                break

            if args.adaptive_max_steps and current_max_steps < args.adaptive_max_steps_ceiling:
                can_check = episodes_total >= int(args.adaptive_max_steps_min_episodes)
                cooldown_ok = (iter_idx - last_adaptive_raise_iter) >= int(args.adaptive_max_steps_cooldown_iters)
                near_budget = (
                    math.isfinite(ep_len_mean)
                    and ep_len_mean >= float(args.adaptive_max_steps_threshold) * float(current_max_steps)
                )

                if can_check and cooldown_ok and near_budget:
                    raised = int(math.ceil(float(current_max_steps) * float(args.adaptive_max_steps_scale)))
                    new_max_steps = min(int(args.adaptive_max_steps_ceiling), max(current_max_steps + 1, raised))

                    if new_max_steps > current_max_steps:
                        _set_algo_max_steps(algo, new_max_steps)
                        current_max_steps = new_max_steps
                        last_adaptive_raise_iter = iter_idx

            if iter_idx % args.checkpoint_every_iters == 0:
                ckpt_path = str(
                    _save_checkpoint_dir(
                        algo,
                        ckpt_dir,
                        tag=f"iter_{iter_idx:06d}",
                    )
                )
                print(f"  checkpoint: {ckpt_path}")

                protected: list[Path] = []
                if best_coverage_ckpt_dir is not None:
                    protected.append(best_coverage_ckpt_dir)
                _cleanup_old_checkpoints(ckpt_dir, keep_latest=2, protected_dirs=protected)

            while episodes_total >= next_print_episode:
                box = _summary_box(
                    title=f"Episode Summary @ {next_print_episode}",
                    episode=next_print_episode,
                    coverage_now=coverage_fraction_mean,
                    collision_rate_now=collision_rate_mean,
                )
                print(box)
                next_print_episode += print_interval

            if episodes_total >= next_plot_episode:
                summary_text = (
                    f"last{len(reward_window)}\n"
                    f"coverage={_fmt_float(100.0 * coverage_fraction_mean if math.isfinite(coverage_fraction_mean) else float('nan'), 2)}%\n"
                    f"collision={_fmt_float(collision_rate_mean, 3)}\n"
                    f"episode={episodes_total}"
                )
                _save_training_plots(history, plot_dir, summary_text=summary_text)
                print(f"[episode {episodes_total}] plots refreshed at {plot_dir}")
                while episodes_total >= next_plot_episode:
                    next_plot_episode += plot_interval

        final_ckpt_path = str(
            _save_checkpoint_dir(
                algo,
                ckpt_dir,
                tag=f"final_iter_{iter_idx:06d}",
            )
        )
        print(f"Final checkpoint: {final_ckpt_path}")

        summary_text = (
            f"last{len(reward_window)}\n"
            f"coverage={_fmt_float(100.0 * (history[-1].get('coverage_fraction_mean', float('nan')) if history else float('nan')), 2)}%\n"
            f"collision={_fmt_float(history[-1].get('collision_rate_mean', float('nan')) if history else float('nan'), 3)}\n"
            f"episode={episodes_total}"
        )
        _save_training_plots(history, plot_dir, summary_text=summary_text)

    finally:
        summary = {
            "run_dir": str(run_dir),
            "checkpoint_dir": str(ckpt_dir),
            "plot_dir": str(plot_dir),
            "total_iters": iter_idx,
            "timesteps_total": timesteps,
            "episodes_total": episodes_total,
            "stop_reason": stop_reason,
            "best_episode_reward_mean": best_reward,
            "best_coverage_fraction": best_coverage if math.isfinite(best_coverage) else float("nan"),
            "best_coverage_iter": int(best_coverage_iter),
            "best_coverage_checkpoint": best_coverage_ckpt_path,
            "recovery_events": int(recovery_events),
            "last": history[-1] if history else {},
            "env_config": cfg_dict,
            "train_config": {
                "mode": args.mode,
                "num_workers": args.num_workers,
                "num_envs_per_worker": args.num_envs_per_worker,
                "num_gpus": args.num_gpus,
                "policy_model": args.policy_model,
                "train_batch_size": args.train_batch_size,
                "sgd_minibatch_size": args.sgd_minibatch_size,
                "num_sgd_iter": args.num_sgd_iter,
                "rollout_fragment_length": args.rollout_fragment_length,
                "batch_mode": args.batch_mode,
                "torch_num_threads": args.torch_num_threads,
                "worker_blas_threads": args.worker_blas_threads,
                "ray_object_store_mb": args.ray_object_store_mb,
                "lr": args.lr,
                "gamma": 0.99,
                "clip_param": args.clip_param,
                "entropy_coeff": args.entropy_coeff,
                "vf_loss_coeff": args.vf_loss_coeff,
                "grad_clip": args.grad_clip,
                "kl_coeff": args.kl_coeff,
                "kl_target": args.kl_target,
                "collapse_recovery": args.collapse_recovery,
                "collapse_warmup_iters": args.collapse_warmup_iters,
                "collapse_min_best_coverage": args.collapse_min_best_coverage,
                "collapse_coverage_drop_ratio": args.collapse_coverage_drop_ratio,
                "collapse_collision_threshold": args.collapse_collision_threshold,
                "collapse_consecutive_iters": args.collapse_consecutive_iters,
                "coverage_stop_enabled": args.coverage_stop_enabled,
                "coverage_stop_threshold": args.coverage_stop_threshold,
                "coverage_stop_window": args.coverage_stop_window,
            },
            "summary_window": {
                "size": len(reward_window),
                "avg_reward": float(sum(reward_window) / len(reward_window)) if reward_window else float("nan"),
                "avg_len": float(sum(len_window) / len(len_window)) if len_window else float("nan"),
                "avg_coverage": float(sum(coverage_window) / len(coverage_window)) if coverage_window else float("nan"),
            },
        }

        with open(run_dir / "training_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        summary_flat: dict[str, Any] = {}
        _flatten_for_csv("", summary, summary_flat)
        with open(run_dir / "training_summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["key", "value"])
            for key in sorted(summary_flat.keys()):
                writer.writerow([key, summary_flat[key]])

        with open(run_dir / "training_history.jsonl", "w", encoding="utf-8") as f:
            for row in history:
                f.write(json.dumps(row) + "\n")

        history_csv_path = run_dir / "training_history.csv"
        if history:
            fieldnames = sorted({k for row in history for k in row.keys()})
            with open(history_csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in history:
                    writer.writerow({k: row.get(k) for k in fieldnames})
        else:
            with open(history_csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["iter"])

        algo.stop()
        ray.shutdown()

        print("=" * 90)
        print("Training complete")
        print("=" * 90)
        print(f"Summary         : {run_dir / 'training_summary.json'}")
        print(f"Summary (CSV)   : {run_dir / 'training_summary.csv'}")
        print(f"History         : {run_dir / 'training_history.jsonl'}")
        print(f"History (CSV)   : {run_dir / 'training_history.csv'}")
        print(f"Config snapshot : {run_dir / 'config_snapshot.json'}")
        print(f"Checkpoints     : {ckpt_dir}")
        print(f"Plots           : {plot_dir}")


if __name__ == "__main__":
    main()
