#!/usr/bin/env python3
import os
import json
import argparse
import shutil
from pathlib import Path
from typing import List, Dict, Any, Tuple

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import subprocess


def read_episode_json(episode_dir: Path) -> Dict[str, Any]:
    json_path = episode_dir / "data.json"
    with json_path.open("r") as f:
        return json.load(f)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def discover_episodes(source_dir: Path) -> List[Path]:
    eps = [p for p in sorted(source_dir.iterdir()) if p.is_dir() and p.name.startswith("episode_")]
    eps.sort(key=lambda p: int(p.name.split("_")[-1]))
    return eps


# Target 43-joint naming and order expected by GR00T example dataset
DEFAULT_STATE_NAMES = [
    # legs (12)
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    # waist (3)
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    # left arm (7)
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    # left hand (7)
    "left_hand_index_0_joint", "left_hand_index_1_joint", "left_hand_middle_0_joint", "left_hand_middle_1_joint",
    "left_hand_thumb_0_joint", "left_hand_thumb_1_joint", "left_hand_thumb_2_joint",
    # right arm (7)
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    # right hand (7)
    "right_hand_index_0_joint", "right_hand_index_1_joint", "right_hand_middle_0_joint", "right_hand_middle_1_joint",
    "right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint",
]


MODALITY_JSON = {
    "state": {
        "left_leg": {"start": 0, "end": 6},
        "right_leg": {"start": 6, "end": 12},
        "waist": {"start": 12, "end": 15},
        "left_arm": {"start": 15, "end": 22},
        "left_hand": {"start": 22, "end": 29},
        "right_arm": {"start": 29, "end": 36},
        "right_hand": {"start": 36, "end": 43},
    },
    "action": {
        "left_leg": {"start": 0, "end": 6},
        "right_leg": {"start": 6, "end": 12},
        "waist": {"start": 12, "end": 15},
        "left_arm": {"start": 15, "end": 22},
        "left_hand": {"start": 22, "end": 29},
        "right_arm": {"start": 29, "end": 36},
        "right_hand": {"start": 36, "end": 43},
    },
    "video": {
        "rs_view": {"original_key": "observation.images.ego_view"}
    },
    "annotation": {
        "human.task_description": {"original_key": "task_index"}
    },
}


def write_video_from_colors(episode_dir: Path, output_path: Path, fps: int):
    colors_dir = episode_dir / "colors"
    images = sorted(colors_dir.glob("*_head.jpg"))
    if not images:
        raise FileNotFoundError(f"No head images found in {colors_dir}")

    first = cv2.imread(str(images[0]))
    if first is None:
        raise RuntimeError(f"Failed to read image: {images[0]}")
    height, width = first.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    ensure_dir(output_path.parent)
    vw = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not vw.isOpened():
        raise RuntimeError(f"Failed to open video writer for {output_path}")

    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height))
        vw.write(frame)

    vw.release()


def to_fixed_length(vec: List[float], target_len: int = 43) -> List[float]:
    if len(vec) == target_len:
        return vec
    if len(vec) > target_len:
        return vec[:target_len]
    # pad with zeros
    return vec + [0.0] * (target_len - len(vec))


def compute_stats(values: np.ndarray) -> Dict[str, List[float]]:
    # values shape: [N, D] or [N]
    arr = np.asarray(values)
    if arr.ndim == 1:
        arr = arr[:, None]
    stats = {}
    stats["mean"] = arr.mean(axis=0).astype(float).tolist()
    stats["std"] = arr.std(axis=0, ddof=0).astype(float).tolist()
    stats["min"] = arr.min(axis=0).astype(float).tolist()
    stats["max"] = arr.max(axis=0).astype(float).tolist()
    q01 = np.quantile(arr, 0.01, axis=0)
    q99 = np.quantile(arr, 0.99, axis=0)
    stats["q01"] = np.asarray(q01, dtype=float).tolist()
    stats["q99"] = np.asarray(q99, dtype=float).tolist()
    return stats


def probe_video_codec_pixfmt(sample_video: Path) -> Tuple[str, str]:
    try:
        # Use ffprobe to extract codec_name and pix_fmt
        cmd = [
            'ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=codec_name,pix_fmt', '-of', 'default=nokey=1:noprint_wrappers=1',
            str(sample_video)
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
        lines = [x.strip() for x in out.splitlines() if x.strip()]
        # Expect two lines: codec_name then pix_fmt (order may vary; handle both)
        codec = 'h264'
        pix_fmt = 'yuv420p'
        for x in lines:
            if x in ('h264','hevc','mpeg4','vp9','av1','libx264','h265','h263'):
                codec = 'h264' if x == 'libx264' else x
            elif x:
                # common pix_fmts
                if any(x.startswith(p) for p in ('yuv','nv','rgb','bgr','gray')):
                    pix_fmt = x
        return codec, pix_fmt
    except Exception:
        return 'h264', 'yuv420p'


def build_info_json(total_episodes: int, total_frames: int, fps: int, codec: str, pix_fmt: str) -> Dict[str, Any]:
    return {
        "codebase_version": "v2.1",
        "robot_type": None,
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": 1,
        "total_videos": total_episodes,
        "total_chunks": 1,
        "chunks_size": total_episodes,
        "fps": fps,
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.images.ego_view": {
                "dtype": "video",
                "shape": [480, 640, 3],
                "names": ["height", "width", "channel"],
                "info": {
                    "video.height": 480,
                    "video.width": 640,
                    "video.codec": codec,
                    "video.pix_fmt": pix_fmt,
                    "video.is_depth_map": False,
                    "video.fps": fps,
                    "video.channels": 3,
                    "has_audio": False,
                },
            },
            "observation.state": {
                "dtype": "float64",
                "shape": [43],
                "names": DEFAULT_STATE_NAMES,
            },
            "action": {
                "dtype": "float64",
                "shape": [43],
                "names": DEFAULT_STATE_NAMES,
            },
            "observation.img_state_delta": {
                "dtype": "float32",
                "shape": [1],
                "names": "img_state_delta",
            },
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
        "discarded_episode_indices": [],
    }


def write_parquet_for_episode(
    out_parquet_path: Path,
    states: List[List[float]],
    actions: List[List[float]],
    img_state_delta: List[float],
    timestamps: List[float],
    frame_indices: List[int],
    episode_index: int,
    global_indices: List[int],
    task_index: int,
):
    ensure_dir(out_parquet_path.parent)

    # Build Arrow arrays
    arr_states = pa.array(states, type=pa.list_(pa.float64()))
    arr_actions = pa.array(actions, type=pa.list_(pa.float64()))
    arr_img_delta = pa.array(img_state_delta, type=pa.float32())
    arr_timestamp = pa.array(timestamps, type=pa.float32())
    arr_frame_idx = pa.array(frame_indices, type=pa.int64())
    arr_episode_idx = pa.array([episode_index] * len(frame_indices), type=pa.int64())
    arr_index = pa.array(global_indices, type=pa.int64())
    arr_task_idx = pa.array([task_index] * len(frame_indices), type=pa.int64())

    table = pa.table({
        "observation.state": arr_states,
        "action": arr_actions,
        "observation.img_state_delta": arr_img_delta,
        "timestamp": arr_timestamp,
        "frame_index": arr_frame_idx,
        "episode_index": arr_episode_idx,
        "index": arr_index,
        "task_index": arr_task_idx,
    })
    pq.write_table(table, out_parquet_path)


def convert(source_dir: Path, target_dir: Path, chunk_size: int = 1000, overwrite: bool = False):
    episodes = discover_episodes(source_dir)
    if not episodes:
        raise RuntimeError(f"No episodes found in {source_dir}")

    if overwrite and target_dir.exists():
        shutil.rmtree(target_dir)
    ensure_dir(target_dir)

    meta_dir = target_dir / "meta"
    ensure_dir(meta_dir)

    data_root = target_dir / "data" / "chunk-000"
    video_root = target_dir / "videos" / "chunk-000" / "observation.images.ego_view"

    episodes_jsonl_path = meta_dir / "episodes.jsonl"
    tasks_jsonl_path = meta_dir / "tasks.jsonl"
    info_json_path = meta_dir / "info.json"
    modality_json_path = meta_dir / "modality.json"
    stats_json_path = meta_dir / "stats.json"

    # Pre-scan unique task strings (goals) across episodes to build a stable index mapping
    goals = []
    for ep_dir in episodes:
        json_file = ep_dir / "data.json"
        if not json_file.exists():
            continue
        content = read_episode_json(ep_dir)
        text = content.get("text", {})
        goal = text.get("goal", "Touch the red block on the table with the robot's right hand.")
        goals.append(goal)
    uniq_goals = []
    seen_goals = set()
    for g in goals:
        if g not in seen_goals:
            seen_goals.add(g)
            uniq_goals.append(g)
    goal_to_idx = {g: i for i, g in enumerate(uniq_goals)}

    total_frames = 0
    fps = 20

    # accumulate stats
    all_states: List[List[float]] = []
    all_actions: List[List[float]] = []
    all_img_delta: List[float] = []
    all_timestamps: List[float] = []
    all_frame_idx: List[int] = []
    all_episode_idx: List[int] = []
    all_index: List[int] = []
    all_task_idx: List[int] = []

    global_index_counter = 0

    # Convert episodes
    with episodes_jsonl_path.open("w") as ep_f:
        for ep_idx, ep_dir in enumerate(episodes):
            json_file = ep_dir / "data.json"
            if not json_file.exists():
                # skip directories without data.json
                continue
            content = read_episode_json(ep_dir)
            ep_data = content.get("data", [])
            if not ep_data:
                continue
            info = content.get("info", {})
            text = content.get("text", {})
            goal = text.get("goal", "Touch the red block on the table with the robot's right hand.")
            task_idx_val = goal_to_idx.get(goal, 0)

            fps = int(info.get("image", {}).get("fps", fps))

            # engine joint ordering (if recorded by sim_main)
            engine_order = info.get("joint_names_order") if isinstance(info, dict) else None
            engine_index = {name: i for i, name in enumerate(engine_order)} if engine_order else None

            # Prepare per-frame arrays
            states: List[List[float]] = []
            actions: List[List[float]] = []
            img_state_delta: List[float] = []
            timestamps: List[float] = []
            frame_indices: List[int] = []
            global_indices: List[int] = []

            last_state_vec = None

            for t, item in enumerate(ep_data):
                st = item.get("states", {})
                ac = item.get("actions", {})

                # joint positions
                jp = st.get("joint_positions", [])
                if isinstance(jp, list):
                    if engine_index and len(jp) >= max(engine_index.values())+1:
                        # map engine order -> target order
                        try:
                            svec_map = {i: float(v) for i, v in enumerate(jp)}
                            svec = []
                            for name in DEFAULT_STATE_NAMES:
                                if name in engine_index:
                                    svec.append(svec_map.get(engine_index[name], 0.0))
                                else:
                                    svec.append(0.0)
                        except Exception:
                            svec = to_fixed_length([float(x) for x in jp], 43)
                    else:
                        svec = to_fixed_length([float(x) for x in jp], 43)
                else:
                    svec = [0.0] * 43

                # joint actions (may be nested like [1, D])
                ja = ac.get("joint_actions", [])
                if isinstance(ja, list):
                    # unwrap nested lists by taking the first dimension repeatedly
                    vec = ja
                    while isinstance(vec, list) and len(vec) > 0 and isinstance(vec[0], list):
                        vec = vec[0]
                    # map if possible
                    if engine_index and isinstance(vec, list) and len(vec) >= max(engine_index.values())+1:
                        try:
                            amap = {i: float(v) for i, v in enumerate(vec)}
                            avec = []
                            for name in DEFAULT_STATE_NAMES:
                                if name in engine_index:
                                    avec.append(amap.get(engine_index[name], 0.0))
                                else:
                                    avec.append(0.0)
                        except Exception:
                            avec = to_fixed_length([float(x) for x in vec], 43)
                    else:
                        try:
                            avec = to_fixed_length([float(x) for x in vec], 43)
                        except Exception:
                            # fallback: flatten once
                            flat = []
                            for x in ja:
                                if isinstance(x, list):
                                    flat.extend(x)
                                else:
                                    flat.append(x)
                            avec = to_fixed_length([float(x) for x in flat], 43)
                else:
                    avec = [0.0] * 43

                states.append(svec)
                actions.append(avec)

                if last_state_vec is None:
                    img_state_delta.append(0.0)
                else:
                    diff = np.asarray(svec) - np.asarray(last_state_vec)
                    img_state_delta.append(float(np.linalg.norm(diff) / np.sqrt(len(svec))))
                last_state_vec = svec

                timestamps.append(float(t) / float(fps))
                frame_indices.append(t)
                global_indices.append(global_index_counter)
                global_index_counter += 1

            # write parquet for episode
            out_parquet = data_root / f"episode_{ep_idx:06d}.parquet"
            write_parquet_for_episode(
                out_parquet, states, actions, img_state_delta, timestamps, frame_indices, ep_idx, global_indices, task_idx_val
            )

            # copy or create video
            src_mp4 = ep_dir / f"{ep_dir.name}.mp4"
            dst_mp4 = video_root / f"episode_{ep_idx:06d}.mp4"
            if src_mp4.exists():
                ensure_dir(dst_mp4.parent)
                shutil.copy2(src_mp4, dst_mp4)
            else:
                write_video_from_colors(ep_dir, dst_mp4, fps)

            # episodes.jsonl entry
            ep_len = len(frame_indices)
            total_frames += ep_len
            ep_entry = {"episode_index": ep_idx, "tasks": [goal], "length": ep_len}
            ep_f.write(json.dumps(ep_entry) + "\n")

            # accumulate stats arrays
            all_states.extend(states)
            all_actions.extend(actions)
            all_img_delta.extend(img_state_delta)
            all_timestamps.extend(timestamps)
            all_frame_idx.extend(frame_indices)
            all_episode_idx.extend([ep_idx] * ep_len)
            all_index.extend(global_indices)
            all_task_idx.extend([task_idx_val] * ep_len)

    # tasks.jsonl (unique tasks with indices)
    with tasks_jsonl_path.open("w") as tf:
        for i, g in enumerate(uniq_goals):
            tf.write(json.dumps({"task_index": i, "task": g}) + "\n")

    # info.json (probe codec/pix_fmt from a sample video if present)
    sample_video = None
    video_dir = target_dir / 'videos' / 'chunk-000' / 'observation.images.ego_view'
    if video_dir.exists():
        vids = sorted(video_dir.glob('episode_*.mp4'))
        if vids:
            sample_video = vids[0]
    codec, pix_fmt = probe_video_codec_pixfmt(sample_video) if sample_video else ('h264','yuv420p')
    info_obj = build_info_json(total_episodes=len(episodes), total_frames=total_frames, fps=fps, codec=codec, pix_fmt=pix_fmt)
    # reflect the actual number of tasks discovered
    info_obj["total_tasks"] = len(uniq_goals)
    with info_json_path.open("w") as f:
        json.dump(info_obj, f, indent=4)

    # modality.json
    with modality_json_path.open("w") as f:
        json.dump(MODALITY_JSON, f, indent=4)

    # stats.json
    stats = {
        "observation.state": compute_stats(np.asarray(all_states, dtype=np.float64)),
        "action": compute_stats(np.asarray(all_actions, dtype=np.float64)),
        "observation.img_state_delta": compute_stats(np.asarray(all_img_delta, dtype=np.float32)),
        "timestamp": compute_stats(np.asarray(all_timestamps, dtype=np.float32)),
        "frame_index": compute_stats(np.asarray(all_frame_idx, dtype=np.int64)),
        "episode_index": compute_stats(np.asarray(all_episode_idx, dtype=np.int64)),
        "index": compute_stats(np.asarray(all_index, dtype=np.int64)),
        "task_index": compute_stats(np.asarray(all_task_idx, dtype=np.int64)),
    }
    with stats_json_path.open("w") as f:
        json.dump(stats, f, indent=4)

    print(f"Done. Converted {len(episodes)} episodes -> {target_dir}")


def main():
    parser = argparse.ArgumentParser(description="Convert Unitree episodes to GR00T N1.5 dataset format")
    parser.add_argument("--source", type=str, required=True, help="Path to source episodes directory (e.g., g1_sim_data)")
    parser.add_argument("--target", type=str, required=True, help="Output dataset directory (GR00T format)")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Episodes per chunk (currently single chunk-000 is used)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite target directory if exists")
    args = parser.parse_args()

    convert(Path(args.source), Path(args.target), chunk_size=args.chunk_size, overwrite=args.overwrite)


if __name__ == "__main__":
    main() 