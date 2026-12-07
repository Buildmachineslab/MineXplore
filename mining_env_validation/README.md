# Surface Validation

This directory contains the scripts, metric definitions, saved CSV metrics, and figures for the MineXplore surface-geometry comparison against the Leung et al. (2017) Chilean underground mine LiDAR dataset.

- `scripts/` — Jagged mesh builder (`06b_build_jagged_v2.py`), ISO-4287 roughness validation (`10_icra_validation.py`), and six-axis similarity scorecard generator (`11_unified_icra_figure.py`).
- `metrics/` — Metric definitions (`metric_definitions.md`), voxel-scale roughness matrix (`validation_matrix.csv`), and six-axis similarity scorecard (`similarity_scorecard.csv`).
- `plots/` — Generated validation figures (`unified_validation.png`, `roughness_comparison.png`, `frequency_analysis.png`, `deviation_heatmap.png`).

To rerun the validation scripts against the source Chilean mine LiDAR file (`12M_lidar.dat`), pass `--real-lidar`:

```bash
python mining_env_validation/scripts/10_icra_validation.py --real-lidar /path/to/12M_lidar.dat
python mining_env_validation/scripts/11_unified_icra_figure.py --real-lidar /path/to/12M_lidar.dat
```
