# MineXplore

This repository contains a MuJoCo underground exploration environment, reinforcement learning workflows, and surface-geometry validation artifacts associated with [MineXplore: An Open-Source Reinforcement Learning Exploration Benchmark for GNSS-Denied Underground Environment](https://arxiv.org/abs/2606.04569). The environment models a mine-derived tunnel network with simulated LiDAR and terrain-dependent motion. This release adapts the project code to the configuration described in the paper.

## Repository Contents

- `mining_env/` — Core Python package: environment, robot, LiDAR, terrain, and exploration configurations (`config.py`), PettingZoo `ParallelEnv` implementation (`parallel_env.py`), Gymnasium single-agent wrapper (`single_agent_env.py`), and MuJoCo MJCF scene and tunnel mesh assets (`mining_information_xml/`).
- `scripts/` — Entry-point scripts for the interactive MuJoCo scene viewer (`02_view_mine.py`), single-seed RLlib PPO training (`20_train_rllib_ppo.py`), and five-seed RLlib PPO training (`21_train_ppo_multiseed.py`).
- `mining_env_validation/` — Surface-geometry validation scripts (`scripts/`), ISO-4287 metric definitions and saved CSV metrics (`metrics/`), and validation figures (`plots/`).
- `requirements.txt`, `requirements-training.txt` — Core environment dependencies and optional RLlib/PyTorch training dependencies.

## Setup

Python 3.10–3.12 is recommended:

```bash
pip install -r requirements.txt
```

For RLlib PPO training (Linux with Ray):

```bash
pip install -r requirements-training.txt
```

## Usage

### Run the single-agent Gymnasium environment

```python
from mining_env.single_agent_env import SingleAgentMiningEnv

env = SingleAgentMiningEnv()
obs, info = env.reset(seed=42)
action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

Environment, sensor, terrain, and reward parameters are configured in `mining_env/config.py`.

### View the MuJoCo mine scene

```bash
python scripts/02_view_mine.py
```

### Run RLlib PPO training

Single-seed training:

```bash
python scripts/20_train_rllib_ppo.py --help
python scripts/20_train_rllib_ppo.py --mode full --seed 42
```

Five-seed training (default seeds `42, 142, 242, 342, 442`):

```bash
python scripts/21_train_ppo_multiseed.py --help
python scripts/21_train_ppo_multiseed.py --mode full
```

## Citation

```bibtex
@misc{seetharamu2026minexplore,
  title         = {MineXplore: An Open-Source Reinforcement Learning Exploration Benchmark for GNSS-Denied Underground Environment},
  author        = {Abhishek Seetharamu and Badrikanath Praharaj and Sreeram M.V.},
  year          = {2026},
  eprint        = {2606.04569},
  archivePrefix = {arXiv}
}
```

## Acknowledgments

The reconstructed tunnel geometry is derived from the Chilean underground mine survey dataset by Leung et al. (2017).

## License

MIT License. See [LICENSE](LICENSE).
