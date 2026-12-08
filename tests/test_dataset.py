"""Integrity checks on the frozen split and on the auto-labeled video frames.

Run with `pytest` once the notebook has built `splits/` and `yolo_dataset/`.
No GPU and no trained model needed.
"""
import csv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "splits"
LABEL_DIR = ROOT / "yolo_dataset" / "labels" / "train"


def read_lines(path):
    if not path.exists():
        pytest.skip(f"{path.relative_to(ROOT)} is missing, run the notebook first")
    return [line for line in path.read_text().splitlines() if line.strip()]


@pytest.fixture(scope="module")
def splits():
    return {name: set(read_lines(SPLITS_DIR / f"{name}.txt"))
            for name in ("train", "val", "test")}


@pytest.fixture(scope="module")
def video_frames():
    return read_lines(SPLITS_DIR / "train_video.txt")


@pytest.fixture(scope="module")
def video_to_id():
    class_list = read_lines(SPLITS_DIR / "classes.txt")
    class_to_id = {name: i for i, name in enumerate(class_list)}

    with (ROOT / "video_class_map.csv").open() as f:
        rows = list(csv.DictReader(f))

    return {row["video_dir"]: class_to_id[row["class_name"]]
            for row in rows if row["class_name"]}


def folder_of(frame_name, folders):
    """Frames are named <video folder>_<video stem>_frameNNNN.jpg."""
    matches = [f for f in folders if frame_name.startswith(f + "_")]
    assert matches, f"{frame_name} does not start with a known video folder"
    return max(matches, key=len)


def test_splits_are_disjoint(splits):
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not splits[a] & splits[b], f"{a} and {b} overlap"


def test_every_video_frame_carries_the_class_of_its_folder(video_frames, video_to_id):
    if not LABEL_DIR.exists():
        pytest.skip("yolo_dataset is missing, run the notebook first")

    for frame_name in video_frames:
        expected = video_to_id[folder_of(frame_name, video_to_id)]
        label_file = LABEL_DIR / (Path(frame_name).stem + ".txt")
        assert label_file.exists(), f"{frame_name} has no label file"

        for line in label_file.read_text().splitlines():
            if line.strip():
                assert int(line.split()[0]) == expected, f"wrong class in {label_file.name}"


def test_no_video_frame_in_val_or_test(splits, video_frames, video_to_id):
    video_set = set(video_frames)
    for name in ("val", "test"):
        assert not splits[name] & video_set, f"video frames leaked into {name}"
        for frame_name in splits[name]:
            assert not any(frame_name.startswith(folder + "_") for folder in video_to_id), \
                f"{frame_name} looks like a video frame but is in {name}"
