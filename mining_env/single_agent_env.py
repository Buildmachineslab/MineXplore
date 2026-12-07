"""Gymnasium single-agent wrapper around MiningParallelEnv."""

from __future__ import annotations

import numpy as np
import gymnasium as gym

from .config import EnvConfig
from .parallel_env import MiningParallelEnv


class SingleAgentMiningEnv(gym.Env):
    """Single-agent Gym API for PPO/RLlib training.

    This wraps the existing PettingZoo ParallelEnv and surfaces only agent_0.
    """

    metadata = {"render_modes": ["none"]}

    def __init__(self, config: EnvConfig | None = None):
        cfg = config or EnvConfig()
        if cfg.num_agents != 1:
            cfg.num_agents = 1
        self.parallel_env = MiningParallelEnv(cfg)
        self.agent_id = self.parallel_env.config.active_agent_ids[0]
        self.observation_space = self.parallel_env.observation_space(self.agent_id)
        self.action_space = self.parallel_env.action_space(self.agent_id)
        self._last_obs: np.ndarray | None = None
        self._needs_reset: bool = True

    @property
    def model(self):
        return self.parallel_env.model

    @property
    def data(self):
        return self.parallel_env.data

    def reset(self, seed: int | None = None, options: dict | None = None):
        observations, infos = self.parallel_env.reset(seed=seed, options=options)
        obs = observations.get(self.agent_id)
        if obs is None:
            obs = np.zeros(self.observation_space.shape, dtype=self.observation_space.dtype)
        self._last_obs = np.asarray(obs, dtype=np.float32)
        self._needs_reset = False
        info = infos.get(self.agent_id, {})
        return self._last_obs, info

    def step(self, action):
        if self._needs_reset:
            raise RuntimeError("step() called before reset() after episode termination/truncation")
        if not self.parallel_env.agents:
            self._needs_reset = True
            raise RuntimeError("Underlying parallel env has no active agents; call reset()")

        action = np.asarray(action, dtype=np.float32)
        observations, rewards, terminations, truncations, infos = self.parallel_env.step(
            {self.agent_id: action}
        )

        reward = float(rewards.get(self.agent_id, 0.0))
        terminated = bool(terminations.get(self.agent_id, False))
        truncated = bool(truncations.get(self.agent_id, False))
        info = infos.get(self.agent_id, {})

        obs_source = observations.get(self.agent_id)
        if obs_source is None and (terminated or truncated):
            obs_source = info.get("terminal_observation")

        if obs_source is not None:
            obs = np.asarray(obs_source, dtype=np.float32)
        elif self._last_obs is not None:
            obs = np.array(self._last_obs, copy=True)
        else:
            obs = np.zeros(self.observation_space.shape, dtype=self.observation_space.dtype)

        self._last_obs = obs
        self._needs_reset = bool(terminated or truncated)
        return obs, reward, terminated, truncated, info

    def set_max_steps(self, max_steps: int) -> None:
        self.parallel_env.set_max_steps(max_steps)

    def close(self):
        self.parallel_env.close()
