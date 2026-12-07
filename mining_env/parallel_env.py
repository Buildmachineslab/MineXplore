"""PettingZoo ParallelEnv for mine exploration in MuJoCo."""

# pyright: reportAttributeAccessIssue=false

from __future__ import annotations

import math
import os
import pickle
import tempfile
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

import gymnasium as gym
import mujoco
import numpy as np
from pettingzoo.utils.env import ParallelEnv
try:
    from shapely import contains_xy as shapely_contains_xy
except Exception:  # pragma: no cover
    shapely_contains_xy = None
from shapely.geometry import Point, box
from shapely.prepared import prep as shapely_prep

from .config import EnvConfig


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class MiningParallelEnv(ParallelEnv):
    """Exploration-first multi-agent mine environment.

    The current training pipeline primarily uses num_agents=1, while the API
    remains parallel-compatible for later multi-agent expansion.
    """

    metadata = {
        "name": "MiningParallelEnv-v0",
        "render_modes": ["none"],
    }

    def __init__(self, config: EnvConfig | None = None):
        self.config = config or EnvConfig()
        self.render_mode = "none"

        if self.config.num_agents < 1:
            raise ValueError("num_agents must be >= 1")
        if self.config.num_agents > self.config.max_agents:
            raise ValueError("num_agents cannot exceed max_agents")

        self.possible_agents = self.config.agent_ids
        self._active_agents = self.config.active_agent_ids
        self.agents: list[str] = []

        self._rng = np.random.default_rng(0)

        self._load_geometry()
        self._build_mujoco_model()
        self._prepare_spaces()

        # Optional observation memory that can persist across episode resets.
        self._persistent_nav_seen_mask = np.zeros((self._grid_rows, self._grid_cols), dtype=bool)

        self._episode_step = 0
        self._agent_state: Dict[str, dict] = {}

    def set_max_steps(self, max_steps: int) -> None:
        """Update episode step budget for future resets.

        Active episodes keep their current per-episode budget; newly reset episodes
        will use the updated value.
        """
        self.config.max_steps = max(1, int(max_steps))

    def _floor_z(self, x: float) -> float:
        """Floor elevation in the mine_world local frame.

        All tunnel walls, floor zones, ceiling, and lights live inside the
        rigid ``mine_world`` body (tilted by 5 deg around the Y-axis), where
        the floor top surface sits uniformly at local z = 0.0.
        """
        return 0.0

    def _terrain_scale_noise(self, x: float) -> tuple[float, float]:
        """Return velocity-scale and slip-noise based on terrain zone."""
        t = self.config.terrain
        if not bool(getattr(t, "enabled", True)):
            return 1.0, 0.0
        if x < t.dry_x_end:
            return t.dry_v_scale, t.dry_noise
        if x < t.muddy_x_end:
            return t.muddy_v_scale, t.muddy_noise
        return t.watery_v_scale, t.watery_noise

    def _load_geometry(self) -> None:
        tunnel_path = Path(self.config.tunnel_polygon_pkl)
        if not tunnel_path.exists():
            raise FileNotFoundError(
                f"Missing tunnel polygon artifact: {tunnel_path}. "
                "Run scripts/01_build_mine_geometry.py --phase all first."
            )

        with open(tunnel_path, "rb") as f:
            self._tunnel_polygon_full = pickle.load(f)

        min_x_full, min_y_full, max_x_full, max_y_full = self._tunnel_polygon_full.bounds
        active_fraction = float(getattr(self.config.spawn, "active_map_fraction", 1.0))
        active_fraction = float(np.clip(active_fraction, 1e-6, 1.0))
        active_x_max = min_x_full + active_fraction * (max_x_full - min_x_full)
        active_clip = box(float(min_x_full), float(min_y_full), float(active_x_max), float(max_y_full))
        active_polygon = self._tunnel_polygon_full.intersection(active_clip)
        if active_polygon.is_empty:
            raise RuntimeError("Active tunnel polygon is empty after applying active_map_fraction")
        if hasattr(active_polygon, "geoms"):
            # MultiPolygon can occur when clipping around disconnected slivers.
            active_polygon = max(active_polygon.geoms, key=lambda g: float(g.area))

        self._active_map_fraction = active_fraction
        self._tunnel_polygon = active_polygon

        min_x, min_y, max_x, max_y = self._tunnel_polygon.bounds
        self._world_bounds = (float(min_x), float(min_y), float(max_x), float(max_y))
        self._world_diag = math.hypot(max_x - min_x, max_y - min_y)

        self._region_a = box(*self.config.spawn.region_a_rect)
        self._region_e = box(*self.config.spawn.region_e_rect)

        # Build occupancy grid from polygon bounds (not hardcoded world dimensions).
        cs = float(self.config.expl.cell_size_m)
        self._cell_size_m = cs
        self._grid_origin = (float(min_x), float(min_y))
        self._grid_cols = max(1, int(math.ceil((max_x - min_x) / cs)))
        self._grid_rows = max(1, int(math.ceil((max_y - min_y) / cs)))

        cx = min_x + (np.arange(self._grid_cols, dtype=np.float64) + 0.5) * cs
        cy = min_y + (np.arange(self._grid_rows, dtype=np.float64) + 0.5) * cs
        cx_grid, cy_grid = np.meshgrid(cx, cy)

        points = np.stack([cx_grid.ravel(), cy_grid.ravel()], axis=1)
        if shapely_contains_xy is not None:
            tunnel_mask_flat = np.asarray(
                shapely_contains_xy(self._tunnel_polygon, points[:, 0], points[:, 1]),
                dtype=bool,
            )
        else:
            prep_poly = shapely_prep(self._tunnel_polygon)
            point_objs = [Point(float(x), float(y)) for x, y in points]
            tunnel_mask_flat = np.array(
                [prep_poly.contains(p) for p in point_objs],
                dtype=bool,
            )
        self._tunnel_mask = tunnel_mask_flat.reshape(self._grid_rows, self._grid_cols)
        self._total_tunnel_cells = int(self._tunnel_mask.sum())

        tunnel_rows, tunnel_cols = np.nonzero(self._tunnel_mask)
        self._tunnel_cell_rows = tunnel_rows.astype(np.int32)
        self._tunnel_cell_cols = tunnel_cols.astype(np.int32)
        self._tunnel_cell_x = (min_x + (self._tunnel_cell_cols + 0.5) * cs).astype(np.float32)
        self._tunnel_cell_y = (min_y + (self._tunnel_cell_rows + 0.5) * cs).astype(np.float32)

        if self._total_tunnel_cells <= 0:
            raise RuntimeError("Computed tunnel mask has zero valid cells")

    def _robot_body_xml(self, agent_id: str) -> str:
        r = self.config.robot
        return (
            f'  <body name="{agent_id}" pos="0 0 {r.half_height_m:.4f}">\n'
            f'    <freejoint name="{agent_id}_free"/>\n'
            f'    <geom name="{agent_id}_geom" type="cylinder" '
            f'size="{r.radius_m:.4f} {r.half_height_m:.4f}" '
            f'mass="{r.mass_kg:.4f}" contype="2" conaffinity="1" '
            f'friction="0.8 0.01 0.001" rgba="0.18 0.52 0.79 1"/>\n'
            f'  </body>\n'
        )

    def _inject_robots_xml(self, xml_text: str) -> str:
        marker = "</worldbody>"
        idx = xml_text.find(marker)
        if idx < 0:
            raise RuntimeError("Could not find </worldbody> in base XML")

        robots_xml = "\n".join(self._robot_body_xml(a) for a in self._active_agents)
        return xml_text[:idx] + robots_xml + xml_text[idx:]

    def _build_mujoco_model(self) -> None:
        xml_path = Path(self.config.xml_path)
        if not xml_path.exists():
            raise FileNotFoundError(
                f"Missing MuJoCo XML: {xml_path}. "
                "Run scripts/01_build_mine_geometry.py --phase all first."
            )

        with open(xml_path, "r", encoding="utf-8") as f:
            base_xml = f.read()

        merged_xml = self._inject_robots_xml(base_xml)

        temp_dir = xml_path.parent
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".xml",
            prefix="_tmp_env_",
            dir=temp_dir,
            delete=False,
            encoding="utf-8",
        ) as tf:
            tf.write(merged_xml)
            temp_xml_path = tf.name

        try:
            self.model = mujoco.MjModel.from_xml_path(temp_xml_path)
        finally:
            if os.path.exists(temp_xml_path):
                os.remove(temp_xml_path)

        self.model.opt.timestep = self.config.physics_dt_s
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        # Read the rigid mine_world frame (uniform 5 deg incline) directly from MuJoCo
        # so robot placement and LiDAR rays stay exactly aligned with the tilted floor/walls.
        mine_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "mine_world")
        if mine_body_id >= 0:
            self._mine_pos = np.array(self.data.xpos[mine_body_id], dtype=np.float64)
            self._mine_rot = np.array(self.data.xmat[mine_body_id], dtype=np.float64).reshape(3, 3)
            self._mine_quat = np.array(self.data.xquat[mine_body_id], dtype=np.float64)
        else:
            self._mine_pos = np.zeros(3, dtype=np.float64)
            self._mine_rot = np.eye(3, dtype=np.float64)
            self._mine_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._mine_quat_inv = np.array(
            [
                self._mine_quat[0],
                -self._mine_quat[1],
                -self._mine_quat[2],
                -self._mine_quat[3],
            ],
            dtype=np.float64,
        )

        # Collect all floor-zone geom IDs to ignore floor-only contacts.
        self._floor_geom_ids: set[int] = set()
        for floor_name in ("floor", "floor_dry", "floor_muddy", "floor_watery"):
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, floor_name)
            if gid >= 0:
                self._floor_geom_ids.add(gid)

        self._agent_body_id: Dict[str, int] = {}
        self._agent_geom_id: Dict[str, int] = {}
        self._geom_to_agent: Dict[int, str] = {}

        for agent in self._active_agents:
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, agent)
            geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{agent}_geom")
            if body_id < 0 or geom_id < 0:
                raise RuntimeError(f"Failed to resolve body/geom IDs for {agent}")
            self._agent_body_id[agent] = body_id
            self._agent_geom_id[agent] = geom_id
            self._geom_to_agent[geom_id] = agent

        self._lidar_angles = np.linspace(
            0.0, 2.0 * math.pi, self.config.lidar.n_beams, endpoint=False
        )

    def _prepare_spaces(self) -> None:
        lidar_rel = np.arctan2(np.sin(self._lidar_angles), np.cos(self._lidar_angles))
        self._front_lidar_mask = np.abs(lidar_rel) <= math.radians(45.0)
        self._left_lidar_mask = (lidar_rel >= math.radians(30.0)) & (lidar_rel <= math.radians(150.0))
        self._right_lidar_mask = (lidar_rel <= -math.radians(30.0)) & (lidar_rel >= -math.radians(150.0))

        lidar_low = np.zeros(self.config.lidar.n_beams, dtype=np.float32)
        lidar_high = np.ones(self.config.lidar.n_beams, dtype=np.float32)

        vel_low = np.array([-1.0, -1.0, -1.0], dtype=np.float32)
        vel_high = np.array([1.0, 1.0, 1.0], dtype=np.float32)

        obs_low_parts = [lidar_low, vel_low]
        obs_high_parts = [lidar_high, vel_high]

        self._include_exploration_features = bool(
            getattr(self.config.expl, "include_exploration_features", False)
        )
        if self._include_exploration_features:
            # Optional exploration features: [coverage_frac, frontier_cos, frontier_sin]
            obs_low_parts.append(np.array([0.0, -1.0, -1.0], dtype=np.float32))
            obs_high_parts.append(np.array([1.0, 1.0, 1.0], dtype=np.float32))

        self._obs_map_start = int(sum(part.size for part in obs_low_parts))

        self._include_local_minimap = bool(
            getattr(self.config.expl, "include_local_minimap", False)
        )
        self._minimap_side = int(getattr(self.config.expl, "local_minimap_side", 5))
        if self._minimap_side < 3 or (self._minimap_side % 2) == 0:
            raise ValueError("expl.local_minimap_side must be odd and >= 3")

        if self._include_local_minimap:
            self._local_minimap_features = self._minimap_side * self._minimap_side
            obs_low_parts.append(np.zeros(self._local_minimap_features, dtype=np.float32))
            obs_high_parts.append(np.ones(self._local_minimap_features, dtype=np.float32))
        else:
            self._local_minimap_features = 0

        self._obs_local_map_end = int(self._obs_map_start + self._local_minimap_features)

        self._include_global_map_memory = bool(
            getattr(self.config.expl, "include_global_map_memory", False)
        )
        if self._include_global_map_memory:
            self._global_map_bins_x = max(1, int(getattr(self.config.expl, "global_map_bins_x", 16)))
            self._global_map_bins_y = max(1, int(getattr(self.config.expl, "global_map_bins_y", 8)))
            self._global_map_features = self._global_map_bins_x * self._global_map_bins_y

            row_bin = (self._tunnel_cell_rows.astype(np.int64) * self._global_map_bins_y) // self._grid_rows
            col_bin = (self._tunnel_cell_cols.astype(np.int64) * self._global_map_bins_x) // self._grid_cols
            self._global_map_bin_ids = (
                row_bin * self._global_map_bins_x + col_bin
            ).astype(np.int32)
            self._global_map_bin_counts = np.bincount(
                self._global_map_bin_ids,
                minlength=self._global_map_features,
            ).astype(np.float32)
            self._global_map_bin_counts = np.maximum(self._global_map_bin_counts, 1.0)

            obs_low_parts.append(np.zeros(self._global_map_features, dtype=np.float32))
            obs_high_parts.append(np.ones(self._global_map_features, dtype=np.float32))
        else:
            self._global_map_bins_x = 0
            self._global_map_bins_y = 0
            self._global_map_features = 0
            self._global_map_bin_ids = np.zeros(0, dtype=np.int32)
            self._global_map_bin_counts = np.ones(1, dtype=np.float32)

        obs_low = np.concatenate(obs_low_parts).astype(np.float32)
        obs_high = np.concatenate(obs_high_parts).astype(np.float32)

        obs_space = gym.spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)
        act_space = gym.spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.observation_spaces = {a: obs_space for a in self.possible_agents}
        self.action_spaces = {a: act_space for a in self.possible_agents}

    @lru_cache(maxsize=None)
    def observation_space(self, agent: str):
        return self.observation_spaces[agent]

    @lru_cache(maxsize=None)
    def action_space(self, agent: str):
        return self.action_spaces[agent]

    def _sample_point_in_region(self, region, robot_clearance: float) -> Point:
        min_x, min_y, max_x, max_y = region.bounds
        for _ in range(5000):
            x = float(self._rng.uniform(min_x, max_x))
            y = float(self._rng.uniform(min_y, max_y))
            p = Point(x, y)
            if not region.contains(p):
                continue
            if not self._tunnel_polygon.contains(p):
                continue
            required = robot_clearance + self.config.robot.radius_m
            if self._tunnel_polygon.boundary.distance(p) < required:
                continue
            return p
        raise RuntimeError("Failed to sample a valid spawn point after 5000 attempts")

    def _sample_region_a_spawn(self) -> Tuple[float, float]:
        if self.config.expl.region_a_use_fixed_spawn:
            target = Point(self.config.expl.region_a_spawn_x, self.config.expl.region_a_spawn_y)
            required = self.config.spawn.min_clearance_m + self.config.robot.radius_m
            if self._tunnel_polygon.contains(target) and self._tunnel_polygon.boundary.distance(target) >= required:
                return float(target.x), float(target.y)

        sampled = self._sample_point_in_region(self._region_a, self.config.spawn.min_clearance_m)
        return float(sampled.x), float(sampled.y)

    def _sample_region_e_spawn(self) -> Tuple[float, float]:
        sampled = self._sample_point_in_region(self._region_e, self.config.spawn.min_clearance_m)
        return float(sampled.x), float(sampled.y)

    def _sample_spawn(self) -> Tuple[float, float]:
        mode = str(self.config.spawn.spawn_mode)
        if mode == "region_ae_random":
            if self._rng.random() < 0.5:
                return self._sample_region_a_spawn()
            return self._sample_region_e_spawn()
        if mode == "region_e":
            return self._sample_region_e_spawn()
        return self._sample_region_a_spawn()

    def _coverage_target_cells(self) -> float:
        target_fraction = float(getattr(self.config.expl, "coverage_target_fraction", 1.0))
        target_fraction = float(np.clip(target_fraction, 1e-6, 1.0))
        return max(1.0, target_fraction * float(self._total_tunnel_cells))

    def _normalized_coverage_fraction(self, cells_seen_count: int | float) -> float:
        return float(
            np.clip(
                float(cells_seen_count) / self._coverage_target_cells(),
                0.0,
                1.0,
            )
        )

    def _mine_local_to_world_pos(self, x: float, y: float, z: float) -> np.ndarray:
        local = np.array([x, y, z], dtype=np.float64)
        return self._mine_pos + self._mine_rot @ local

    def _world_to_mine_local_pos(self, p_world: np.ndarray) -> np.ndarray:
        return self._mine_rot.T @ (np.asarray(p_world, dtype=np.float64) - self._mine_pos)

    def _set_robot_pose(self, agent: str, x: float, y: float, yaw: float) -> None:
        qadr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{agent}_free")
        ]

        z_local = self._floor_z(x) + self.config.robot.half_height_m
        p_world = self._mine_local_to_world_pos(x, y, z_local)
        self.data.qpos[qadr + 0] = p_world[0]
        self.data.qpos[qadr + 1] = p_world[1]
        self.data.qpos[qadr + 2] = p_world[2]

        q_yaw = np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], dtype=np.float64)
        q_world = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(q_world, self._mine_quat, q_yaw)
        self.data.qpos[qadr + 3] = q_world[0]
        self.data.qpos[qadr + 4] = q_world[1]
        self.data.qpos[qadr + 5] = q_world[2]
        self.data.qpos[qadr + 6] = q_world[3]

    def _get_pose(self, agent: str) -> Tuple[float, float, float]:
        qadr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{agent}_free")
        ]
        p_world = np.array(
            [
                float(self.data.qpos[qadr + 0]),
                float(self.data.qpos[qadr + 1]),
                float(self.data.qpos[qadr + 2]),
            ],
            dtype=np.float64,
        )
        p_local = self._world_to_mine_local_pos(p_world)

        q_world = np.array(
            [
                float(self.data.qpos[qadr + 3]),
                float(self.data.qpos[qadr + 4]),
                float(self.data.qpos[qadr + 5]),
                float(self.data.qpos[qadr + 6]),
            ],
            dtype=np.float64,
        )
        q_local = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(q_local, self._mine_quat_inv, q_world)
        yaw = _wrap_angle(2.0 * math.atan2(float(q_local[3]), float(q_local[0])))
        return float(p_local[0]), float(p_local[1]), yaw

    def _compute_lidar(self, agent: str, yaw: float) -> tuple[np.ndarray, np.ndarray]:
        n = self.config.lidar.n_beams
        pnt = np.array(
            [
                self.data.xpos[self._agent_body_id[agent]][0],
                self.data.xpos[self._agent_body_id[agent]][1],
                self.data.xpos[self._agent_body_id[agent]][2],
            ],
            dtype=np.float64,
        )

        angles = self._lidar_angles + yaw
        vecs_local = np.zeros((n, 3), dtype=np.float64)
        vecs_local[:, 0] = np.cos(angles)
        vecs_local[:, 1] = np.sin(angles)
        vecs = np.ascontiguousarray((self._mine_rot @ vecs_local.T).T, dtype=np.float64)

        geomid = np.full(n, -1, dtype=np.int32)
        dist = np.full(n, -1.0, dtype=np.float64)

        mujoco.mj_multiRay(
            self.model,
            self.data,
            pnt,
            vecs.ravel(),
            None,
            1,
            self._agent_body_id[agent],
            geomid,
            dist,
            n,
            self.config.lidar.max_range_m,
        )

        dist = np.where(dist < 0.0, self.config.lidar.max_range_m, dist)

        if self.config.lidar.noise_sigma_m > 0.0:
            dist = dist + self._rng.normal(0.0, self.config.lidar.noise_sigma_m, size=n)

        if self._rng.random() < self.config.lidar.dropout_prob_per_scan:
            width = int(
                self._rng.integers(
                    self.config.lidar.dropout_min_width,
                    self.config.lidar.dropout_max_width + 1,
                )
            )
            start = int(self._rng.integers(0, n))
            for k in range(width):
                dist[(start + k) % n] = self.config.lidar.max_range_m

        raw = np.clip(dist, self.config.lidar.min_range_m, self.config.lidar.max_range_m).astype(np.float32)
        norm = (raw - self.config.lidar.min_range_m) / (
            self.config.lidar.max_range_m - self.config.lidar.min_range_m
        )
        return raw, norm.astype(np.float32)

    def _mark_seen_cells(
        self,
        agent: str,
        px: float,
        py: float,
        yaw: float,
        raw_lidar_dists: np.ndarray,
    ) -> int:
        """Vectorized ray sampling over all beams; returns new cell count."""
        if raw_lidar_dists.size == 0:
            return 0

        angles = self._lidar_angles + yaw
        max_r = self.config.lidar.max_range_m
        half = max(self._cell_size_m * 0.5, 1e-6)

        n_samples = max(2, int(max_r / half) + 1)
        ts = np.linspace(0.0, max_r, n_samples, dtype=np.float32)

        r_clipped = np.minimum(raw_lidar_dists.astype(np.float32), max_r)
        mask_t = ts[None, :] <= r_clipped[:, None]

        xs = px + ts[None, :] * np.cos(angles[:, None])
        ys = py + ts[None, :] * np.sin(angles[:, None])

        ox, oy = self._grid_origin
        cols = ((xs - ox) / self._cell_size_m).astype(np.int32)
        rows = ((ys - oy) / self._cell_size_m).astype(np.int32)

        valid = (
            mask_t
            & (cols >= 0)
            & (cols < self._grid_cols)
            & (rows >= 0)
            & (rows < self._grid_rows)
        )

        if not np.any(valid):
            return 0

        valid_rows = rows[valid]
        valid_cols = cols[valid]
        packed = valid_rows * self._grid_cols + valid_cols
        uniq = np.unique(packed)
        if uniq.size == 0:
            return 0

        pair_rows = uniq // self._grid_cols
        pair_cols = uniq % self._grid_cols

        tunnel_hits = self._tunnel_mask[pair_rows, pair_cols]
        if not np.any(tunnel_hits):
            return 0

        pair_rows = pair_rows[tunnel_hits]
        pair_cols = pair_cols[tunnel_hits]

        seen = self._agent_state[agent]["seen_mask"]
        unseen = ~seen[pair_rows, pair_cols]
        if not np.any(unseen):
            return 0

        new_rows = pair_rows[unseen]
        new_cols = pair_cols[unseen]
        seen[new_rows, new_cols] = True

        nav_seen = self._agent_state[agent].get("nav_seen_mask")
        if nav_seen is not None:
            nav_seen[new_rows, new_cols] = True

        if bool(getattr(self.config.expl, "persistent_navigation_memory", False)):
            self._persistent_nav_seen_mask[new_rows, new_cols] = True

        new_cells = int(new_rows.size)
        self._agent_state[agent]["cells_seen_count"] += new_cells
        self._agent_state[agent]["new_cells_total"] += new_cells
        return new_cells

    def _compute_frontier_features(
        self,
        agent: str,
        px: float,
        py: float,
        yaw: float,
    ) -> tuple[float, float, float]:
        state = self._agent_state[agent]
        coverage_fraction = self._normalized_coverage_fraction(state["cells_seen_count"])

        unseen = ~state["seen_mask"][self._tunnel_cell_rows, self._tunnel_cell_cols]
        if not np.any(unseen):
            return coverage_fraction, 0.0, 0.0

        unseen_x = self._tunnel_cell_x[unseen]
        unseen_y = self._tunnel_cell_y[unseen]
        dx = unseen_x - px
        dy = unseen_y - py
        nearest = int(np.argmin(dx * dx + dy * dy))

        bearing = math.atan2(float(dy[nearest]), float(dx[nearest]))
        rel = _wrap_angle(bearing - yaw)
        return coverage_fraction, math.cos(rel), math.sin(rel)

    def _compute_local_minimap(self, agent: str, px: float, py: float) -> np.ndarray:
        side = int(self._minimap_side)
        radius = side // 2
        values = np.zeros(side * side, dtype=np.float32)

        ox, oy = self._grid_origin
        base_col = int((px - ox) / self._cell_size_m)
        base_row = int((py - oy) / self._cell_size_m)
        state = self._agent_state[agent]
        seen = state.get("nav_seen_mask", state["seen_mask"])

        k = 0
        for dr in range(-radius, radius + 1):
            rr = base_row + dr
            for dc in range(-radius, radius + 1):
                cc = base_col + dc
                val = 0.0
                if 0 <= rr < self._grid_rows and 0 <= cc < self._grid_cols and self._tunnel_mask[rr, cc]:
                    val = 1.0 if seen[rr, cc] else 0.5
                values[k] = val
                k += 1

        return values

    def _compute_global_memory_map(self, agent: str) -> np.ndarray:
        if not self._include_global_map_memory:
            return np.zeros(0, dtype=np.float32)

        state = self._agent_state[agent]
        seen = state.get("nav_seen_mask", state["seen_mask"])
        seen_tunnel = seen[self._tunnel_cell_rows, self._tunnel_cell_cols].astype(np.float32)

        # Local/global map encoding parity:
        # seen cell -> 1.0, unseen tunnel cell -> 0.5.
        bin_values = 0.5 + 0.5 * seen_tunnel
        bin_sums = np.bincount(
            self._global_map_bin_ids,
            weights=bin_values,
            minlength=self._global_map_features,
        ).astype(np.float32)
        return (bin_sums / self._global_map_bin_counts).astype(np.float32)

    def _build_actor_obs(self, agent: str) -> np.ndarray:
        state = self._agent_state[agent]
        px, py, yaw = self._get_pose(agent)
        lidar_norm = state.get("last_lidar_norm")
        if lidar_norm is None:
            _, lidar_norm = self._compute_lidar(agent, yaw)

        v_prev_norm, w_prev_norm = state["prev_action_norm"]
        vel_feats = np.array([v_prev_norm, 0.0, w_prev_norm], dtype=np.float32)

        parts = [lidar_norm, vel_feats]
        if self._include_exploration_features:
            coverage_fraction, frontier_cos, frontier_sin = self._compute_frontier_features(
                agent, px, py, yaw
            )
            parts.append(
                np.array([coverage_fraction, frontier_cos, frontier_sin], dtype=np.float32)
            )
        if self._include_local_minimap:
            parts.append(self._compute_local_minimap(agent, px, py))
        if self._include_global_map_memory:
            parts.append(self._compute_global_memory_map(agent))
        return np.concatenate(parts).astype(np.float32)

    def _apply_action_safety_filter(self, agent: str, v_cmd: float, w_cmd: float) -> tuple[float, float, float, bool]:
        expl = self.config.expl
        if not bool(getattr(expl, "use_action_safety_filter", False)):
            return v_cmd, w_cmd, float(self.config.lidar.max_range_m), False

        state = self._agent_state[agent]
        last_lidar = state.get("last_lidar_raw")
        if last_lidar is None or int(getattr(last_lidar, "size", 0)) == 0:
            return v_cmd, w_cmd, float(self.config.lidar.max_range_m), False

        raw = np.asarray(last_lidar, dtype=np.float32)
        front_min = float(np.min(raw[self._front_lidar_mask])) if np.any(self._front_lidar_mask) else float(np.min(raw))
        left_min = float(np.min(raw[self._left_lidar_mask])) if np.any(self._left_lidar_mask) else front_min
        right_min = float(np.min(raw[self._right_lidar_mask])) if np.any(self._right_lidar_mask) else front_min

        front_th = float(getattr(expl, "safety_front_distance_m", 0.0))
        hard_th = float(getattr(expl, "safety_hard_stop_distance_m", 0.0))
        turn_gain = float(getattr(expl, "safety_turn_gain", 0.0))
        reverse_speed = float(getattr(expl, "safety_reverse_speed_mps", 0.0))

        if front_th <= 0.0:
            return v_cmd, w_cmd, front_min, False

        hard_th = max(1e-6, min(front_th, hard_th if hard_th > 0.0 else front_th))

        v_adj = float(v_cmd)
        w_adj = float(w_cmd)
        applied = False

        if front_min < front_th:
            closeness = max(0.0, (front_th - front_min) / front_th)

            if v_adj > 0.0:
                v_adj = v_adj * max(0.0, 1.0 - closeness)
                applied = True

            if turn_gain > 0.0:
                clearance_bias = (left_min - right_min) / max(front_th, 1e-6)
                turn_bias = float(
                    np.clip(clearance_bias, -1.0, 1.0)
                    * self.config.robot.w_max_radps
                    * turn_gain
                    * closeness
                )
                if abs(turn_bias) > 1e-9:
                    w_adj += turn_bias
                    applied = True

        if front_min < hard_th and reverse_speed > 0.0 and v_adj > 0.0:
            reverse_scale = max(0.0, (hard_th - front_min) / hard_th)
            v_adj = -reverse_speed * reverse_scale
            applied = True

        v_adj = float(np.clip(v_adj, -self.config.robot.v_max_mps, self.config.robot.v_max_mps))
        w_adj = float(np.clip(w_adj, -self.config.robot.w_max_radps, self.config.robot.w_max_radps))
        return v_adj, w_adj, front_min, applied

    def _detect_collisions(self) -> Dict[str, bool]:
        collided = {a: False for a in self.agents}

        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = int(c.geom1)
            g2 = int(c.geom2)

            a1 = self._geom_to_agent.get(g1)
            a2 = self._geom_to_agent.get(g2)

            if a1 is None and a2 is None:
                continue

            if g1 in self._floor_geom_ids or g2 in self._floor_geom_ids:
                continue

            if a1 is not None:
                collided[a1] = True
            if a2 is not None:
                collided[a2] = True

        return collided

    def _compute_reward(
        self,
        agent: str,
        new_cells: int,
        in_collision: bool,
        frontier_cos: float,
        min_lidar_m: float,
    ) -> float:
        """Exploration reward with one-time milestones and per-step shaping."""
        reward = 0.0
        state = self._agent_state[agent]
        expl = self.config.expl
        milestone_05 = float(getattr(expl, "milestone_05", 0.0))
        milestone_10 = float(getattr(expl, "milestone_10", 0.0))
        milestone_15 = float(getattr(expl, "milestone_15", 0.0))
        milestone_20 = float(getattr(expl, "milestone_20", 0.0))
        milestone_25 = float(getattr(expl, "milestone_25", 0.0))
        milestone_50 = float(getattr(expl, "milestone_50", 0.0))
        milestone_75 = float(getattr(expl, "milestone_75", 0.0))
        frontier_bonus = float(getattr(expl, "frontier_bonus_per_step", 0.0))
        alive_bonus = float(getattr(expl, "alive_bonus_per_step", 0.0))
        wall_proximity_threshold_m = float(getattr(expl, "wall_proximity_threshold_m", 0.0))
        wall_proximity_penalty_scale = float(getattr(expl, "wall_proximity_penalty_scale", 0.0))

        coverage_frac = self._normalized_coverage_fraction(state["cells_seen_count"])
        state["prev_coverage_fraction"] = coverage_frac
        hit = state["coverage_milestones_hit"]

        # Dense per-cell exploration reward: delta_c * (g_scale / C_total),
        # or step penalty when no new cells are discovered (paper Eq. 2).
        if new_cells > 0:
            per_cell_gain = float(expl.step_exploration_gain) / max(float(self._total_tunnel_cells), 1.0)
            reward += float(new_cells) * per_cell_gain
        else:
            reward += float(expl.revisit_penalty)

        # One-time coverage milestone bonuses.
        if coverage_frac >= 0.05 and 5 not in hit:
            reward += milestone_05
            hit.add(5)
        if coverage_frac >= 0.10 and 10 not in hit:
            reward += milestone_10
            hit.add(10)
        if coverage_frac >= 0.15 and 15 not in hit:
            reward += milestone_15
            hit.add(15)
        if coverage_frac >= 0.20 and 20 not in hit:
            reward += milestone_20
            hit.add(20)
        if coverage_frac >= 0.25 and 25 not in hit:
            reward += milestone_25
            hit.add(25)
        if coverage_frac >= 0.50 and 50 not in hit:
            reward += milestone_50
            hit.add(50)
        if coverage_frac >= 0.75 and 75 not in hit:
            reward += milestone_75
            hit.add(75)

        # Optional shaping terms (all zero by default).
        reward += frontier_bonus * max(0.0, frontier_cos)
        reward += alive_bonus

        if wall_proximity_threshold_m > 0.0 and wall_proximity_penalty_scale > 0.0:
            closeness = max(0.0, (wall_proximity_threshold_m - float(min_lidar_m)) / wall_proximity_threshold_m)
            reward -= wall_proximity_penalty_scale * closeness

        if in_collision:
            reward += float(expl.collision_penalty)

        return float(reward)

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        persistent_nav_memory = bool(getattr(self.config.expl, "persistent_navigation_memory", False))
        if not persistent_nav_memory:
            self._persistent_nav_seen_mask.fill(False)

        mujoco.mj_resetData(self.model, self.data)

        self.agents = list(self._active_agents)
        self._episode_step = 0
        self._agent_state = {}

        for agent in self.agents:
            spawn_x, spawn_y = self._sample_spawn()
            yaw = float(self._rng.uniform(-math.pi, math.pi))
            self._set_robot_pose(agent, spawn_x, spawn_y, yaw)

            step_budget = int(self.config.max_steps)
            if persistent_nav_memory:
                nav_seen_mask = np.array(self._persistent_nav_seen_mask, copy=True)
            else:
                nav_seen_mask = np.zeros((self._grid_rows, self._grid_cols), dtype=bool)

            self._agent_state[agent] = {
                "start_xy": (spawn_x, spawn_y),
                "step_budget": step_budget,
                "seen_mask": np.zeros((self._grid_rows, self._grid_cols), dtype=bool),
                "nav_seen_mask": nav_seen_mask,
                "cells_seen_count": 0,
                "new_cells_total": 0,
                "prev_coverage_fraction": 0.0,
                "coverage_milestones_hit": set(),
                "prev_action_norm": (0.0, 0.0),
                "speed_mps": 0.0,
                "no_move_count": 0,
                "reward_total": 0.0,
                "steps": 0,
                "collision_steps": 0,
                "trajectory": [(spawn_x, spawn_y)],
                "last_lidar_raw": np.full(
                    self.config.lidar.n_beams,
                    self.config.lidar.max_range_m,
                    dtype=np.float32,
                ),
                "last_lidar_norm": np.ones(self.config.lidar.n_beams, dtype=np.float32),
                "safety_front_min_m": float(self.config.lidar.max_range_m),
                "safety_filter_applied": False,
            }

        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        observations = {}
        infos = {}

        for agent in self.agents:
            px, py, yaw = self._get_pose(agent)
            raw_lidar, norm_lidar = self._compute_lidar(agent, yaw)
            self._agent_state[agent]["last_lidar_raw"] = raw_lidar
            self._agent_state[agent]["last_lidar_norm"] = norm_lidar
            new_cells = self._mark_seen_cells(agent, px, py, yaw, raw_lidar)

            obs = self._build_actor_obs(agent)
            observations[agent] = obs

            coverage = self._normalized_coverage_fraction(self._agent_state[agent]["cells_seen_count"])
            nav_seen_mask = self._agent_state[agent]["nav_seen_mask"]
            nav_cells_seen_count = int(nav_seen_mask[self._tunnel_mask].sum())
            nav_memory_fraction = float(nav_cells_seen_count / self._total_tunnel_cells)
            self._agent_state[agent]["prev_coverage_fraction"] = coverage
            infos[agent] = {
                "spawn_xy": self._agent_state[agent]["start_xy"],
                "step_budget": self._agent_state[agent]["step_budget"],
                "new_cells_seen_initial": int(new_cells),
                "coverage_fraction": coverage,
                "coverage_target_fraction": float(
                    np.clip(float(getattr(self.config.expl, "coverage_target_fraction", 1.0)), 1e-6, 1.0)
                ),
                "coverage_target_cells": float(self._coverage_target_cells()),
                "nav_memory_fraction": nav_memory_fraction,
                "nav_memory_cells_seen_count": nav_cells_seen_count,
                "cells_seen_count": int(self._agent_state[agent]["cells_seen_count"]),
                "total_tunnel_cells": int(self._total_tunnel_cells),
            }

        return observations, infos

    def step(self, actions):
        if not self.agents:
            return {}, {}, {}, {}, {}

        # Apply kinematic update.
        for agent in list(self.agents):
            state = self._agent_state[agent]
            act = np.asarray(actions.get(agent, np.zeros(2, dtype=np.float32)), dtype=np.float32)
            act = np.clip(act, -1.0, 1.0)

            v_raw = float(act[0] * self.config.robot.v_max_mps)
            w_raw = float(act[1] * self.config.robot.w_max_radps)
            v_cmd, w_cmd, safety_front_min_m, safety_applied = self._apply_action_safety_filter(
                agent,
                v_raw,
                w_raw,
            )
            state["safety_front_min_m"] = float(safety_front_min_m)
            state["safety_filter_applied"] = bool(safety_applied)

            x, y, yaw = self._get_pose(agent)
            v_scale, noise_std = self._terrain_scale_noise(x)

            v = v_cmd * v_scale
            w = w_cmd * v_scale
            if noise_std > 0.0:
                v += float(self._rng.normal(0.0, noise_std))
                w += float(self._rng.normal(0.0, noise_std * 0.5))

            dt = self.config.control_dt_s
            x_new = x + v * math.cos(yaw) * dt
            y_new = y + v * math.sin(yaw) * dt
            yaw_new = _wrap_angle(yaw + w * dt)

            self._set_robot_pose(agent, x_new, y_new, yaw_new)

            state["prev_action_norm"] = (
                float(np.clip(v / max(self.config.robot.v_max_mps, 1e-9), -1.0, 1.0)),
                float(np.clip(w / max(self.config.robot.w_max_radps, 1e-9), -1.0, 1.0)),
            )
            state["speed_mps"] = abs(v)

        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self._episode_step += 1
        collided = self._detect_collisions()

        observations = {}
        rewards = {}
        terminations = {}
        truncations = {}
        infos = {}
        surviving_agents = []

        for agent in list(self.agents):
            state = self._agent_state[agent]
            step_budget = int(state.get("step_budget", self.config.max_steps))

            px, py, yaw = self._get_pose(agent)
            raw_lidar, norm_lidar = self._compute_lidar(agent, yaw)
            state["last_lidar_raw"] = raw_lidar
            state["last_lidar_norm"] = norm_lidar

            new_cells = self._mark_seen_cells(agent, px, py, yaw, raw_lidar)
            agent_point = Point(px, py)
            # Real contact only: MuJoCo contact list (filtered for floor) is the
            # ground truth for wall hits. out_of_tunnel is kept as a safety net
            # because the kinematic update bypasses physics and could teleport the
            # robot through geometry. Proximity-to-boundary is no longer a collision.
            out_of_tunnel = not self._tunnel_polygon.contains(agent_point)
            in_collision = bool(collided.get(agent, False) or out_of_tunnel)
            if in_collision:
                state["collision_steps"] += 1

            # Compute frontier direction for reward shaping before reward call.
            _, frontier_cos_val, _ = self._compute_frontier_features(agent, px, py, yaw)
            reward = self._compute_reward(
                agent,
                new_cells,
                in_collision,
                frontier_cos_val,
                float(np.min(raw_lidar)) if raw_lidar.size > 0 else float(self.config.lidar.max_range_m),
            )

            state["steps"] += 1
            state["reward_total"] += reward
            state["trajectory"].append((px, py))

            if state["speed_mps"] < self.config.expl.no_movement_speed_mps:
                state["no_move_count"] += 1
            else:
                state["no_move_count"] = 0

            no_movement_truncated = (
                state["no_move_count"] >= self.config.expl.no_movement_window_steps
            )
            timeout = self._episode_step >= step_budget
            collision_hit_limit = max(
                1,
                int(getattr(self.config.expl, "collision_terminate_after_hits", 1)),
            )
            collision_terminated = bool(
                bool(getattr(self.config.expl, "collision_terminal", False))
                and state["collision_steps"] >= collision_hit_limit
            )
            terminated = collision_terminated
            truncated = bool((not collision_terminated) and (timeout or no_movement_truncated))

            coverage_fraction = self._normalized_coverage_fraction(state["cells_seen_count"])
            milestone_hit = state["coverage_milestones_hit"]

            actor_obs = self._build_actor_obs(agent)
            frontier_alignment = float(max(0.0, frontier_cos_val))
            map_feats = actor_obs[self._obs_map_start :]
            minimap_mean = float(np.mean(map_feats)) if map_feats.size > 0 else 0.0
            local_map_feats = actor_obs[self._obs_map_start : self._obs_local_map_end]
            local_minimap_mean = float(np.mean(local_map_feats)) if local_map_feats.size > 0 else 0.0
            global_map_mean = float("nan")
            if self._include_global_map_memory and self._global_map_features > 0:
                global_map_mean = float(np.mean(actor_obs[self._obs_local_map_end :]))

            nav_seen_mask = state.get("nav_seen_mask", state["seen_mask"])
            nav_cells_seen_count = int(nav_seen_mask[self._tunnel_mask].sum())
            nav_memory_fraction = float(nav_cells_seen_count / self._total_tunnel_cells)

            rewards[agent] = float(reward)
            terminations[agent] = terminated
            truncations[agent] = truncated

            info = {
                "coverage_fraction": coverage_fraction,
                "coverage_target_fraction": float(
                    np.clip(float(getattr(self.config.expl, "coverage_target_fraction", 1.0)), 1e-6, 1.0)
                ),
                "coverage_target_cells": float(self._coverage_target_cells()),
                "new_cells_seen": int(new_cells),
                "cells_seen_count": int(state["cells_seen_count"]),
                "total_tunnel_cells": int(self._total_tunnel_cells),
                "frontier_alignment": frontier_alignment,
                "minimap_mean": minimap_mean,
                "local_minimap_mean": local_minimap_mean,
                "global_map_mean": global_map_mean,
                "collision": in_collision,
                "collision_terminated": collision_terminated,
                "collision_steps": int(state["collision_steps"]),
                "collision_terminate_after_hits": int(collision_hit_limit),
                "timeout": bool(timeout),
                "no_movement_truncated": bool(no_movement_truncated),
                "nav_memory_fraction": nav_memory_fraction,
                "nav_memory_cells_seen_count": nav_cells_seen_count,
                "safety_front_min_m": float(state.get("safety_front_min_m", self.config.lidar.max_range_m)),
                "safety_filter_applied": bool(state.get("safety_filter_applied", False)),
                "milestone_05_reached": bool(5 in milestone_hit),
                "milestone_10_reached": bool(10 in milestone_hit),
                "milestone_15_reached": bool(15 in milestone_hit),
                "milestone_20_reached": bool(20 in milestone_hit),
                "milestone_25_reached": bool(25 in milestone_hit),
                "milestone_50_reached": bool(50 in milestone_hit),
                "milestone_75_reached": bool(75 in milestone_hit),
                "reward_step": float(reward),
                "trajectory_length": int(len(state["trajectory"])),
            }

            if terminated or truncated:
                info["terminal_observation"] = np.array(actor_obs, copy=True)
                info["episode"] = {
                    "reward_total": float(state["reward_total"]),
                    "steps": int(state["steps"]),
                    "max_steps_budget": int(step_budget),
                    "coverage_fraction": float(coverage_fraction),
                    "coverage_target_fraction": float(
                        np.clip(float(getattr(self.config.expl, "coverage_target_fraction", 1.0)), 1e-6, 1.0)
                    ),
                    "coverage_target_cells": float(self._coverage_target_cells()),
                    "nav_memory_fraction": nav_memory_fraction,
                    "nav_memory_cells_seen_count": nav_cells_seen_count,
                    "cells_seen_count": int(state["cells_seen_count"]),
                    "total_tunnel_cells": int(self._total_tunnel_cells),
                    "new_cells_total": int(state["new_cells_total"]),
                    "avg_new_cells_per_step": float(
                        state["new_cells_total"] / max(state["steps"], 1)
                    ),
                    "collision_terminated": collision_terminated,
                    "collision_steps": int(state["collision_steps"]),
                    "collision_terminate_after_hits": int(collision_hit_limit),
                    "timeout": bool(timeout),
                    "no_movement_truncated": bool(no_movement_truncated),
                    "safety_front_min_m": float(state.get("safety_front_min_m", self.config.lidar.max_range_m)),
                    "safety_filter_applied": bool(state.get("safety_filter_applied", False)),
                    "milestone_05_reached": bool(5 in milestone_hit),
                    "milestone_10_reached": bool(10 in milestone_hit),
                    "milestone_15_reached": bool(15 in milestone_hit),
                    "milestone_20_reached": bool(20 in milestone_hit),
                    "milestone_25_reached": bool(25 in milestone_hit),
                    "milestone_50_reached": bool(50 in milestone_hit),
                    "milestone_75_reached": bool(75 in milestone_hit),
                    "trajectory_length": int(len(state["trajectory"])),
                }
            else:
                surviving_agents.append(agent)
                observations[agent] = actor_obs

            infos[agent] = info

        self.agents = surviving_agents
        return observations, rewards, terminations, truncations, infos

    def get_tunnel_mask(self) -> np.ndarray:
        return np.array(self._tunnel_mask, copy=True)

    def get_agent_seen_mask(self, agent: str = "agent_0") -> np.ndarray:
        state = self._agent_state.get(agent)
        if state is None:
            return np.zeros((self._grid_rows, self._grid_cols), dtype=bool)
        return np.array(state["seen_mask"], copy=True)

    def get_agent_trajectory(self, agent: str = "agent_0") -> list[tuple[float, float]]:
        state = self._agent_state.get(agent)
        if state is None:
            return []
        return list(state.get("trajectory", []))

    def get_grid_spec(self) -> dict:
        return {
            "origin": tuple(self._grid_origin),
            "cell_size_m": float(self._cell_size_m),
            "rows": int(self._grid_rows),
            "cols": int(self._grid_cols),
        }

    def close(self):
        return


def make_env(num_agents: int = 1, max_steps: int = 6000, seed: int = 0) -> MiningParallelEnv:
    """Convenience helper for scripts and notebooks."""
    cfg = replace(EnvConfig(), num_agents=num_agents, max_steps=max_steps)
    env = MiningParallelEnv(config=cfg)
    env.reset(seed=seed)
    return env
