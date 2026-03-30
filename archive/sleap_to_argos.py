import argparse
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
import sleap_io as sio


def collect_ordered_files(root_dir: Path, suffix: str):
    files = []

    subdirs = [p for p in root_dir.iterdir() if p.is_dir()]

    for sub in sorted(subdirs, key=lambda p: int(p.name)):
        chunk_files = [
            f for f in sub.iterdir()
            if f.is_file() and f.name.endswith(suffix)
        ]
        chunk_files = sorted(chunk_files, key=lambda p: int(p.stem.split(".")[0]))
        files.extend(chunk_files)

    return files


def extract_thorax(labels, node_index=1):
    """
    Extract thorax (node_index) coordinates from sleap-io Labels.

    Returns:
        coords: ndarray of shape (frames, individuals, 2)
                filled with NaNs where detections are missing.
    """
    lfs = labels.labeled_frames

    if not lfs:
        return np.zeros((0, 0, 2))

    # infer number of individuals from max instances seen
    n_individuals = max(len(lf.instances) for lf in lfs)

    n_frames = len(lfs)
    coords = np.full((n_frames, n_individuals, 2), np.nan)

    for f, lf in enumerate(lfs):
        for i, inst in enumerate(lf.instances):
            if node_index >= len(inst.points):
                continue

            pt = inst.points[node_index]

            # pt is a numpy.void with 'xy' field containing [x, y] array
            x, y = pt['xy']

            if np.isfinite(x) and np.isfinite(y):
                coords[f, i] = (x, y)

    return coords


def merge_sleap_chunks(slp_files, output_csv, node_index=1):
    rows = []
    global_frame = 0

    for slp in tqdm(slp_files, desc="Merging SLEAP chunks"):
        labels = sio.load_slp(slp)
        thorax = extract_thorax(labels, node_index=node_index)

        frames, individuals, _ = thorax.shape

        for f in range(frames):
            for i in range(individuals):
                x, y = thorax[f, i]
                # ARGOS expects top-left corner; offset so box is centered on thorax
                box_size = 20
                rows.append({
                    "frame": global_frame + f,
                    "trackid": i,
                    "x": x - box_size / 2,
                    "y": y - box_size / 2,
                    "w": box_size,
                    "h": box_size,
                })

        global_frame += frames

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)


def merge_videos(video_files, output_video):
    list_file = output_video.with_suffix(".txt")

    with open(list_file, "w") as f:
        for v in video_files:
            f.write(f"file '{v.resolve()}'\n")

    cmd = [
        "ffmpeg",
        "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(list_file),
        "-map", "0:v:0",
        "-c:v", "copy",
        "-an",
        str(output_video),
    ]

    subprocess.run(cmd, check=True)
    list_file.unlink()


def main():
    parser = argparse.ArgumentParser(
        description="Merge SLEAP .slp chunks and video chunks for ARGOS"
    )
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("video_name", type=str)

    args = parser.parse_args()

    source_dir = args.source_dir
    video_name = args.video_name

    video_root = source_dir / video_name
    sleap_root = source_dir / f"{video_name}_sleap_analysed"
    output_dir = source_dir / f"{video_name}_argos"

    if not video_root.exists():
        raise FileNotFoundError(video_root)
    if not sleap_root.exists():
        raise FileNotFoundError(sleap_root)

    output_dir.mkdir(exist_ok=True)

    video_files = collect_ordered_files(video_root, ".mp4")
    slp_files = collect_ordered_files(sleap_root, ".predictions.slp")

    if len(video_files) != len(slp_files):
        raise RuntimeError(
            f"Video chunks ({len(video_files)}) != SLEAP chunks ({len(slp_files)})"
        )

    merged_video = output_dir / f"{video_name}_merged.mp4"
    merged_csv = output_dir / f"{video_name}_thorax_tracks.csv"

    print("Merging videos...")
    merge_videos(video_files, merged_video)

    print("Merging SLEAP predictions...")
    merge_sleap_chunks(slp_files, merged_csv, node_index=1)

    print("\nAll done.")
    print(f"ARGOS video : {merged_video}")
    print(f"ARGOS tracks: {merged_csv}")


if __name__ == "__main__":
    main()
