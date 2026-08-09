#!/usr/bin/env python3
"""Create the small metadata subset needed to convert nuScenes v1.0-mini.

The official CAN bus archive covers all 1000 scenes and is much larger than
the mini split. UniAD's converter only consumes ``pose`` messages, so for a
training-chain smoke test we derive them from the ego poses in v1.0-mini.
This is not a replacement for official CAN bus data in metric experiments.
"""

import argparse
import json
from pathlib import Path


def load_table(root: Path, name: str):
    with (root / f"{name}.json").open() as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", default="data/nuscenes")
    args = parser.parse_args()

    dataroot = Path(args.dataroot)
    table_root = dataroot / "v1.0-mini"
    scenes = {row["token"]: row for row in load_table(table_root, "scene")}
    samples = load_table(table_root, "sample")
    calibrated = {
        row["token"]: row
        for row in load_table(table_root, "calibrated_sensor")
    }
    sensors = {
        row["token"]: row for row in load_table(table_root, "sensor")
    }
    lidar_by_sample = {}
    for row in load_table(table_root, "sample_data"):
        sensor = sensors[calibrated[row["calibrated_sensor_token"]]["sensor_token"]]
        if row["is_key_frame"] and sensor["channel"] == "LIDAR_TOP":
            lidar_by_sample[row["sample_token"]] = row
    ego_poses = {row["token"]: row for row in load_table(table_root, "ego_pose")}
    can_dir = dataroot / "can_bus"
    can_dir.mkdir(parents=True, exist_ok=True)

    grouped = {token: [] for token in scenes}
    for sample in samples:
        lidar = lidar_by_sample[sample["token"]]
        pose = ego_poses[lidar["ego_pose_token"]]
        grouped[sample["scene_token"]].append(
            {
                "utime": sample["timestamp"],
                "pos": pose["translation"],
                "orientation": pose["rotation"],
                "accel": [0.0, 0.0, 0.0],
                "rotation_rate": [0.0, 0.0, 0.0],
                "vel": [0.0, 0.0, 0.0],
            }
        )

    for token, rows in grouped.items():
        rows.sort(key=lambda row: row["utime"])
        target = can_dir / f"{scenes[token]['name']}_pose.json"
        target.write_text(json.dumps(rows, separators=(",", ":")) + "\n")
        print(f"{target}: {len(rows)} derived pose records")

    (can_dir / "MINI_DERIVED_POSE_ONLY.md").write_text(
        "# Mini derived CAN pose metadata\n\n"
        "These ten `*_pose.json` files are derived from `v1.0-mini` key-frame "
        "ego poses. Acceleration, rotation rate and velocity are zero-filled. "
        "They are sufficient for a training-chain smoke, but not for official "
        "metric claims.\n"
    )


if __name__ == "__main__":
    main()
