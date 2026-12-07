"""Configuration objects for the mining exploration environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

# Absolute repo root so paths work regardless of CWD (critical for RLlib workers).
_REPO_ROOT = Path(__file__).resolve().parent.parent

Rect = Tuple[float, float, float, float]


@dataclass
class RobotSpec:
    """Robot geometry and kinematic limits."""

    radius_m: float = 0.35
    height_m: float = 0.22
    half_height_m: float = 0.11
    mass_kg: float = 28.0
    v_max_mps: float = 1.5
    w_max_radps: float = 1.5

    wheel_diameter_m: float = 0.30
    wheel_radius_m: float = 0.15
    wheel_width_m: float = 0.08
    axle_track_m: float = 0.60
    axle_to_caster_m: float = 0.45


@dataclass
class LidarSpec:
    """LiDAR simulation settings."""

    # Current PPO observation adds exploration/minimap features on top of lidar.
    n_beams: int = 16
    min_range_m: float = 0.12
    # 10 m range per plan spec; denser gradient signal in narrow tunnels vs 30 m.
    max_range_m: float = 10.0
    noise_sigma_m: float = 0.01
    # Disabled during training; re-enable for robustness evaluation after convergence.
    dropout_prob_per_scan: float = 0.0
    dropout_min_width: int = 1
    dropout_max_width: int = 2


@dataclass
class RewardSpec:
    """Reward shaping and terminal bonuses."""

    # Disabled: the 90/10 rule scales progress_gain = 1/start_dist, causing 10× reward
    # magnitude variation between short (10 m) and long (100 m) tasks.  The value
    # function cannot generalize across such varying scales.  Use a fixed progress_gain.
    enforce_90_10_rule: bool = False
    progress_fraction_of_terminal: float = 0.10
    milestone_fraction_of_terminal: float = 0.90

    # Milestone weights are normalized internally when 90/10 scaling is enabled.
    milestone_weight_25: float = 1.0
    milestone_weight_50: float = 2.0
    milestone_weight_75: float = 3.0

    # Fixed progress reward: 0.1 * 0.15 m/step = 0.015 per step moving at max speed,
    # which is positive over the step_penalty (-0.005).  Consistent across task distances.
    progress_gain: float = 0.1
    step_penalty: float = -0.005
    milestone_25: float = 1.0
    milestone_50: float = 2.0
    milestone_75: float = 3.0
    goal_bonus: float = 10.0
    collision_penalty: float = -10.0


@dataclass
class ExplorationSpec:
    """Exploration task parameters and reward decomposition (paper Section IV).

    Per-step reward:
        r = delta_c * (step_exploration_gain / C_total)
            + (revisit_penalty if delta_c == 0 else 0)
            + milestone_bonus
            + (collision_penalty if collision else 0)
    """

    # Coverage grid.
    cell_size_m: float = 2.0
    # Coverage normalization target in (0, 1]. 1.0 uses the full tunnel cell count.
    coverage_target_fraction: float = 1.0

    # Dense exploration gain g = step_exploration_gain / C_total per newly discovered cell.
    step_exploration_gain: float = 10.0
    revisit_penalty: float = -0.002

    # One-time milestone bonuses (paper Section IV-D: 25% -> +15, 50% -> +30, 75% -> +45).
    milestone_05: float = 0.0
    milestone_10: float = 0.0
    milestone_15: float = 0.0
    milestone_20: float = 0.0
    milestone_25: float = 15.0
    milestone_50: float = 30.0
    milestone_75: float = 45.0

    # Collision penalty for actual MuJoCo contact. Episodes end via truncation only.
    collision_penalty: float = -15.0
    collision_terminal: bool = False
    collision_terminate_after_hits: int = 1

    # Optional extra shaping terms (disabled by default to match Eq. 2).
    frontier_bonus_per_step: float = 0.0
    wall_proximity_threshold_m: float = 0.0
    wall_proximity_penalty_scale: float = 0.0

    # Optional action-level safety filter (disabled by default).
    use_action_safety_filter: bool = False
    safety_front_distance_m: float = 1.6
    safety_hard_stop_distance_m: float = 0.9
    safety_turn_gain: float = 1.3
    safety_reverse_speed_mps: float = 0.25

    alive_bonus_per_step: float = 0.0

    # Fixed entrance-region spawn anchor with random fallback if clearance check fails.
    region_a_spawn_x: float = 82.0
    region_a_spawn_y: float = 92.0
    region_a_use_fixed_spawn: bool = True

    # Early truncation when robot speed remains below threshold for window steps.
    no_movement_speed_mps: float = 0.01
    no_movement_window_steps: int = 100

    # Optional observation extensions (all False by default for the 19-dim paper observation:
    # 16 LiDAR ranges + 3 command-history values [v_prev_norm, 0.0, w_prev_norm]).
    include_exploration_features: bool = False
    include_local_minimap: bool = False
    local_minimap_side: int = 5
    global_map_bins_x: int = 16
    global_map_bins_y: int = 8
    include_global_map_memory: bool = False
    persistent_navigation_memory: bool = False


@dataclass
class SpawnSpec:
    """Spawn and goal sampling settings."""

    # region_a: always spawn in entrance region A.
    spawn_mode: str = "region_a"

    region_a_rect: Rect = (35.0, 55.0, 130.0, 130.0)
    region_e_rect: Rect = (600.0, 88.0, 690.0, 168.0)

    # Keep only this fraction of tunnel x-extent active (anchored at region A).
    # 0.8 means environment is reduced by 20% from the far end side.
    active_map_fraction: float = 1.0

    curriculum_min_start_goal_dist_m: float = 10.0
    curriculum_max_start_goal_dist_m: float = 120.0
    # LOS constraint disabled: narrow mine tunnels rarely have LOS between distant points;
    # the 5000-attempt sampler raises RuntimeError, crashing training runs.
    curriculum_require_line_of_sight: bool = False

    feasibility_margin: float = 0.98

    min_clearance_m: float = 0.5
    min_start_goal_dist_m: float = 50.0


@dataclass
class TerrainSpec:
    """Incline and terrain zone parameters (matches XML mine_world rigid body)."""

    # Master switch for terrain-induced kinematic effects (zone speed/noise).
    enabled: bool = True

    # Global Y-axis rigid incline applied to mine_world in chilean_mine_geometry.xml.
    incline_deg: float = 5.0
    incline_rad: float = 0.0872665
    slope_x_max: float = 697.0   # tunnel x-length in mine-local frame (m)

    # Zone x-boundaries in mine-local frame (m): dry=[0,dry_x_end), muddy=[dry_x_end,muddy_x_end), watery=[muddy_x_end,697]
    dry_x_end: float = 558.0     # 80% of tunnel length
    muddy_x_end: float = 662.0   # next 15%; final 5% is watery

    # Kinematic friction multipliers per zone [sliding fraction, slip noise std].
    dry_v_scale: float = 1.00
    dry_noise: float = 0.00
    muddy_v_scale: float = 0.70
    muddy_noise: float = 0.04
    watery_v_scale: float = 0.40
    watery_noise: float = 0.10


@dataclass
class CrossSectionSpec:
    """Octagonal tunnel cross-section profile parameters.

    Geometry (symmetric 45° chamfers top and bottom):
      - long_to_short_ratio_r = 2.0  →  long wall ≈ 2× chamfer edge length
      - chamfer depth c = h / (2 + r*√2)  ≈ 0.725 m for h=3.5, r=2
      - short edge  = c*√2  ≈ 1.025 m
      - long side   = h - 2c ≈ 2.050 m   (vertical wall)
      - floor, ceiling, and vertical side walls are the long faces (~2.05 m)
      - top/bottom corner faces are the short angled faces (~1.025 m)

    profile_type "rectangular" keeps the original flat-wall shell.
    profile_type "octagon"     uses the derived chamfer geometry.
    """

    profile_type: str = "octagon"          # "rectangular" | "octagon"
    tunnel_height_h: float = 3.5           # total tunnel height (m) — must not change
    long_to_short_ratio_r: float = 2.0     # long-to-short edge ratio
    chamfer_depth_c: float = 0.0           # 0 = auto-derive; set non-zero to override
    chamfer_angle_deg: float = 45.0        # corner bevel angle (degrees)
    geometry_version: str = "octagon_v1"   # tags OBJ and XML for experiment tracking

    def chamfer_depth(self) -> float:
        """Derived chamfer depth: c = h / (2 + r*√2). Uses override if set."""
        import math
        if self.chamfer_depth_c > 0.0:
            return self.chamfer_depth_c
        return self.tunnel_height_h / (2.0 + self.long_to_short_ratio_r * math.sqrt(2.0))


@dataclass
class EnvConfig:
    """Top-level environment config."""

    # Absolute paths so CWD never matters — critical for RLlib rollout workers.
    # Uses mining_env/mining_information_xml as the single canonical asset root.
    xml_path: Path = _REPO_ROOT / "mining_env/mining_information_xml/chilean_mine_geometry.xml"
    tunnel_polygon_pkl: Path = _REPO_ROOT / "mining_env/mining_information_xml/meshes/tunnel_polygon.pkl"

    max_agents: int = 3
    num_agents: int = 1

    physics_dt_s: float = 0.005
    control_dt_s: float = 0.1

    max_steps: int = 6000
    mode_specific_horizon: bool = True
    ae_route_max_steps: int = 6000
    success_radius_m: float = 1.0
    # 200 steps = 20 s; gives agent enough time to navigate around obstacles before
    # being flagged as stuck (100 steps / 10 s was too aggressive for exploration).
    stuck_window_steps: int = 200
    stuck_min_progress_m: float = 1.0

    robot: RobotSpec = field(default_factory=RobotSpec)
    lidar: LidarSpec = field(default_factory=LidarSpec)
    reward: RewardSpec = field(default_factory=RewardSpec)
    expl: ExplorationSpec = field(default_factory=ExplorationSpec)
    spawn: SpawnSpec = field(default_factory=SpawnSpec)
    terrain: TerrainSpec = field(default_factory=TerrainSpec)
    cross_section: CrossSectionSpec = field(default_factory=CrossSectionSpec)

    @property
    def agent_ids(self) -> list[str]:
        return [f"agent_{i}" for i in range(self.max_agents)]

    @property
    def active_agent_ids(self) -> list[str]:
        return self.agent_ids[: self.num_agents]
