#!/usr/bin/env python3
"""Merge local LeRobot v2.1 datasets into one contiguous local dataset.

Inputs are converter outputs with one parquet and one video per episode. The
merger preserves features and video bytes, renumbers episode/global indices,
and recomputes numeric per-episode and aggregate statistics from the rewritten
parquet records. It does not contact the Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CHUNK_SIZE = 1000


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def feature_width(feature: dict[str, Any]) -> int | None:
    if feature["dtype"] in {"video", "image", "string"}:
        return None
    return math.prod(feature["shape"])


def numeric_stats(table: pa.Table, features: dict[str, Any]) -> dict[str, dict[str, list[float] | list[int]]]:
    output: dict[str, dict[str, list[float] | list[int]]] = {}
    for key, feature in features.items():
        width = feature_width(feature)
        if width is None or key not in table.column_names:
            continue
        values = np.asarray(table[key].to_pylist())
        values = values.reshape(len(values), width).astype(np.float64)
        output[key] = {
            "min": values.min(axis=0).tolist(),
            "max": values.max(axis=0).tolist(),
            "mean": values.mean(axis=0).tolist(),
            "std": values.std(axis=0).tolist(),
            "count": [len(values)],
        }
    return output


def aggregate_stats(per_episode: list[dict[str, dict[str, list[float] | list[int]]]]) -> dict[str, dict[str, list[float] | list[int]]]:
    output: dict[str, dict[str, list[float] | list[int]]] = {}
    for key in sorted({key for stats in per_episode for key in stats}):
        values = [stats[key] for stats in per_episode if key in stats]
        counts = np.asarray([item["count"][0] for item in values], dtype=np.float64)
        means = np.asarray([item["mean"] for item in values], dtype=np.float64)
        stds = np.asarray([item["std"] for item in values], dtype=np.float64)
        total = counts.sum()
        mean = (means * counts[:, None]).sum(axis=0) / total
        variance = ((stds**2 + (means - mean) ** 2) * counts[:, None]).sum(axis=0) / total
        output[key] = {
            "min": np.min(np.asarray([item["min"] for item in values]), axis=0).tolist(),
            "max": np.max(np.asarray([item["max"] for item in values]), axis=0).tolist(),
            "mean": mean.tolist(),
            "std": np.sqrt(variance).tolist(),
            "count": [int(total)],
        }
    return output


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def compatible_features(reference: dict[str, Any], candidate: dict[str, Any], source: Path) -> None:
    if reference != candidate:
        raise ValueError(f"feature schema differs in {source}")


def merge(inputs: list[Path], output: Path, overwrite: bool) -> dict[str, int]:
    if not inputs:
        raise ValueError("provide at least one input")
    sources = [path.resolve() for path in inputs]
    for source in sources:
        if not (source / "meta" / "info.json").is_file():
            raise ValueError(f"not a v2.1 dataset: {source}")

    source_infos = [read_json(source / "meta" / "info.json") for source in sources]
    if any(info.get("codebase_version") != "v2.1" for info in source_infos):
        raise ValueError("all inputs must have codebase_version v2.1")
    features = copy.deepcopy(source_infos[0]["features"])
    fps = source_infos[0]["fps"]
    robot_type = source_infos[0].get("robot_type")
    for source, info in zip(sources[1:], source_infos[1:], strict=True):
        compatible_features(features, info["features"], source)
        if info["fps"] != fps or info.get("robot_type") != robot_type:
            raise ValueError(f"fps or robot type differs in {source}")

    if output.exists():
        if not overwrite:
            raise FileExistsError(f"output already exists: {output}; pass --overwrite")
        shutil.rmtree(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))

    task_to_index: dict[str, int] = {}
    episodes: list[dict[str, Any]] = []
    per_episode_stats: list[dict[str, dict[str, list[float] | list[int]]]] = []
    global_index = 0
    target_episode = 0
    video_keys = [key for key, feature in features.items() if feature["dtype"] == "video"]

    try:
        for source, info in zip(sources, source_infos, strict=True):
            task_rows = read_jsonl(source / "meta" / "tasks.jsonl")
            source_tasks = {int(row["task_index"]): row["task"] for row in task_rows}
            source_episodes = sorted(read_jsonl(source / "meta" / "episodes.jsonl"), key=lambda row: row["episode_index"])
            if len(source_episodes) != info["total_episodes"]:
                raise ValueError(f"episode metadata count does not match info.json in {source}")
            for source_episode in source_episodes:
                source_index = int(source_episode["episode_index"])
                data_path = source / "data" / f"chunk-{source_index // CHUNK_SIZE:03d}" / f"episode_{source_index:06d}.parquet"
                if not data_path.is_file():
                    raise FileNotFoundError(data_path)
                table = pq.read_table(data_path)
                length = len(table)
                if length != int(source_episode["length"]):
                    raise ValueError(f"episode length mismatch: {data_path}")
                source_task_ids = [int(value) for value in table["task_index"].to_pylist()]
                unknown = set(source_task_ids) - set(source_tasks)
                if unknown:
                    raise ValueError(f"unknown task indices {sorted(unknown)} in {data_path}")
                for task_id in source_task_ids:
                    task_to_index.setdefault(source_tasks[task_id], len(task_to_index))
                rewritten = []
                for name, column in zip(table.column_names, table.columns, strict=True):
                    if name == "episode_index":
                        rewritten.append(pa.array([target_episode] * length, type=pa.int64()))
                    elif name == "frame_index":
                        rewritten.append(pa.array(range(length), type=pa.int64()))
                    elif name == "index":
                        rewritten.append(pa.array(range(global_index, global_index + length), type=pa.int64()))
                    elif name == "task_index":
                        rewritten.append(pa.array([task_to_index[source_tasks[value]] for value in source_task_ids], type=pa.int64()))
                    else:
                        rewritten.append(column)
                table = pa.Table.from_arrays(rewritten, names=table.column_names)
                target_data = stage / "data" / f"chunk-{target_episode // CHUNK_SIZE:03d}" / f"episode_{target_episode:06d}.parquet"
                target_data.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(table, target_data, compression="zstd")
                for key in video_keys:
                    source_video = source / "videos" / f"chunk-{source_index // CHUNK_SIZE:03d}" / key / f"episode_{source_index:06d}.mp4"
                    if not source_video.is_file():
                        raise FileNotFoundError(source_video)
                    target_video = stage / "videos" / f"chunk-{target_episode // CHUNK_SIZE:03d}" / key / f"episode_{target_episode:06d}.mp4"
                    link_or_copy(source_video, target_video)
                tasks = [source_tasks[task_id] for task_id in sorted(set(source_task_ids))]
                episodes.append({"episode_index": target_episode, "tasks": tasks, "length": length})
                per_episode_stats.append(numeric_stats(table, features))
                global_index += length
                target_episode += 1

        info = {
            "codebase_version": "v2.1",
            "robot_type": robot_type,
            "total_episodes": target_episode,
            "total_frames": global_index,
            "total_tasks": len(task_to_index),
            "total_videos": target_episode * len(video_keys),
            "total_chunks": math.ceil(target_episode / CHUNK_SIZE),
            "chunks_size": CHUNK_SIZE,
            "fps": fps,
            "splits": {"train": f"0:{target_episode}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4" if video_keys else None,
            "features": features,
        }
        write_json(stage / "meta" / "info.json", info)
        write_jsonl(stage / "meta" / "tasks.jsonl", [{"task_index": index, "task": task} for task, index in task_to_index.items()])
        write_jsonl(stage / "meta" / "episodes.jsonl", episodes)
        write_jsonl(
            stage / "meta" / "episodes_stats.jsonl",
            [{"episode_index": index, "stats": stats} for index, stats in enumerate(per_episode_stats)],
        )
        write_json(stage / "meta" / "stats.json", aggregate_stats(per_episode_stats))
        stage.rename(output)
        return {"episodes": target_episode, "frames": global_index, "videos": target_episode * len(video_keys)}
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="converted v2.1 dataset directories")
    parser.add_argument("--output", required=True, type=Path, help="merged v2.1 dataset directory")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    print(json.dumps(merge(args.inputs, args.output, args.overwrite), indent=2))


if __name__ == "__main__":
    main()
