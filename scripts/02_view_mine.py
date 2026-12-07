"""Open the mine scene in the MuJoCo viewer."""

import importlib
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
ASSET_DIR = os.path.join(REPO_ROOT, "mining_env", "mining_information_xml")
XML_PATH = os.path.join(ASSET_DIR, "chilean_mine_geometry.xml")
TUNNEL_GEOJSON_PATH = os.path.join(ASSET_DIR, "tunnel.geojson")


def load_mujoco_modules():
    """Import MuJoCo modules at runtime with a clear error path."""
    try:
        mujoco = importlib.import_module("mujoco")
        mujoco_viewer = importlib.import_module("mujoco.viewer")
        return mujoco, mujoco_viewer
    except ModuleNotFoundError as exc:
        print("ERROR: MuJoCo Python package is not available in the current interpreter.")
        print(f"DETAIL: {exc}")
        print(
            "TIP: run with workspace venv: "
            "./.venv/bin/python 02_view_mine.py"
        )
        sys.exit(1)


def xml_contains_legacy_marker(path):
    """Return True when XML header still indicates old tilemap pipeline."""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            head = "".join([next(f, "") for _ in range(50)])
        return "Tilemap Rock Approach" in head
    except Exception:
        return False


def _iter_xy_from_coords(coords):
    """Yield (x, y) pairs from nested GeoJSON coordinate arrays."""
    if not isinstance(coords, list):
        return
    if coords and isinstance(coords[0], (int, float)) and len(coords) >= 2:
        yield float(coords[0]), float(coords[1])
        return
    for item in coords:
        yield from _iter_xy_from_coords(item)


def load_tunnel_bounds():
    """Load tunnel bounds from Phase 1 geojson if available."""
    if not os.path.exists(TUNNEL_GEOJSON_PATH):
        return None
    try:
        with open(TUNNEL_GEOJSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        feats = data.get("features", [])
        if not feats:
            return None
        geom = feats[0].get("geometry", {})
        coords = geom.get("coordinates", [])
        pts = list(_iter_xy_from_coords(coords))
        if not pts:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return min(xs), min(ys), max(xs), max(ys)
    except Exception:
        return None


def set_initial_camera(mujoco, model, data, viewer):
    """Start from an interior tunnel camera so shell walls and lights are visible."""
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    # Ensure stale UI toggles do not hide mesh groups between viewer sessions.
    for group_idx in range(len(viewer.opt.geomgroup)):
        viewer.opt.geomgroup[group_idx] = 1

    # Transform mine-local entrance point into world coordinates if mine_world is tilted.
    mujoco.mj_forward(model, data)
    local_target = [120.0, 95.0, 2.8]
    mine_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mine_world")
    if mine_id >= 0:
        pos = data.xpos[mine_id]
        mat = data.xmat[mine_id].reshape(3, 3)
        world_target = pos + mat @ local_target
    else:
        world_target = local_target

    viewer.cam.lookat[0] = float(world_target[0])
    viewer.cam.lookat[1] = float(world_target[1])
    viewer.cam.lookat[2] = float(world_target[2])
    viewer.cam.distance = 45.0
    viewer.cam.elevation = -12.0
    viewer.cam.azimuth = 0.0

    # Show light gizmos so tunnel lights are immediately visible during debugging.
    viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_LIGHT] = 1

    print("  Camera: interior tunnel view (near entrance, looking along tunnel)")
    print("  Geom groups: all enabled (0-5)")
    print("  Light markers: enabled")


def main():
    if not os.path.exists(XML_PATH):
        print(f"ERROR: {XML_PATH} not found.")
        print("Run: python3 01_build_mine_geometry.py --phase all")
        sys.exit(1)

    print(f"Loading: {XML_PATH}")
    if xml_contains_legacy_marker(XML_PATH):
        print("WARNING: XML metadata indicates legacy tilemap scene.")
        print("WARNING: Rebuild with: python3 01_build_mine_geometry.py --phase all")

    mujoco, mujoco_viewer = load_mujoco_modules()

    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    print(
        f"  Loaded: {model.ngeom} geoms | nmesh={model.nmesh} | "
        f"World extent={model.stat.extent:.1f} m"
    )
    if model.nmesh == 0:
        print("WARNING: No mesh assets loaded (nmesh=0).")

    print()
    print("Opening viewer...")
    print("  Start mode: free overview camera.")
    print("  Use mouse drag to orbit and scroll to zoom.")
    print("  Drag to orbit. Scroll to zoom. Escape to close.")
    print()
    print("  TIP: If screen is black or crashes, run as:")
    print("    MUJOCO_GL=glfw ./.venv/bin/python scripts/02_view_mine.py")
    print()

    with mujoco_viewer.launch_passive(model, data) as viewer:
        set_initial_camera(mujoco, model, data, viewer)

        print("Viewer running. Close the window to exit.")
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()


if __name__ == "__main__":
    main()
