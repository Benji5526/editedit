"""Training tools: how the validation part is chosen, and what the evaluation counts. Uses hand-made images, label files and
fake detectors - no model, no footage."""
import importlib
import json
import os
import sys

import cv2
import numpy as np
import pytest

TRAINING = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training")


@pytest.fixture
def tools(tmp_path, monkeypatch):
    monkeypatch.setenv("MOZ_DATA_DIR", str(tmp_path / "data"))          # keep everything out of the real data folder
    monkeypatch.syspath_prepend(TRAINING)
    for name in ("common", "evaluate", "make_dataset"):
        sys.modules.pop(name, None)
    common = importlib.import_module("common")
    assert common.DATA_DIR.startswith(str(tmp_path))
    yield importlib.import_module("evaluate"), importlib.import_module("make_dataset")
    for name in ("common", "evaluate", "make_dataset"):
        sys.modules.pop(name, None)


class Box:
    def __init__(self, *b):
        self.box = b


class ByName:
    """Fake detector: boxes per image, looked up by a number drawn into the top-left corner."""

    def __init__(self, table):
        self.table = table

    def detect(self, img):
        return [Box(*b) for b in self.table.get(int(round(img[:16, :16, 0].mean() / 30)), [])]


def dataset(tmp_path, frames):
    """frames: {(video, frame): [truth boxes in pixels]} on 200x100 images."""
    img_dir, lab_dir = tmp_path / "images", tmp_path / "labels"
    img_dir.mkdir()
    lab_dir.mkdir()
    for k, ((video, frame), truth) in enumerate(sorted(frames.items())):
        img = np.zeros((100, 200, 3), np.uint8)
        img[:16, :16] = k * 30                                             # survives JPEG, unlike a single pixel
        cv2.imwrite(str(img_dir / f"{video}_{frame:07d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 100])
        (lab_dir / f"{video}_{frame:07d}.txt").write_text(
            "\n".join(f"0 {(x1 + x2) / 400:.6f} {(y1 + y2) / 200:.6f} {(x2 - x1) / 200:.6f} {(y2 - y1) / 100:.6f}" for x1, y1, x2, y2 in truth),
            encoding="utf-8")
    return str(img_dir), str(lab_dir)


T = (50, 20, 100, 60)


def test_counts_misses_coverage_extras_and_runs(tools, tmp_path):
    ev, _ = tools
    frames = {("a", i): [T] for i in range(6)}
    frames[("a", 6)] = []                                                  # a background image
    images, labels = dataset(tmp_path, frames)
    table = {0: [T], 1: [(60, 30, 90, 50)], 2: [], 3: [], 4: [T], 5: [T, (150, 70, 180, 90)], 6: [(10, 10, 30, 30)]}
    r = ev.evaluate(ByName(table), images, labels, grow_frac=0.0)
    assert (r["images"], r["videos"], r["regions"]) == (7, 1, 6)
    assert r["missed_regions"] == 2 and r["miss_runs"] == 1 and r["longest_miss_run"] == 2 and r["frames_with_a_miss"] == 2
    assert r["extra_boxes"] == 2 and r["extra_per_image"] == round(2 / 7, 3)          # one beside the region, one on the background image
    assert r["regions_covered_under_90pct"] == 3                                      # two missed, one half-sized box
    assert abs(r["coverage_mean"] - 0.55) < 0.01                                         # (1 + 0.3 + 0 + 0 + 1 + 1) / 6
    grown = ev.evaluate(ByName(table), images, labels, grow_frac=0.5)                 # the app grows boxes: the small one now covers it
    assert grown["regions_covered_under_90pct"] == 2 and grown["missed_regions"] == 2


def test_runs_are_counted_per_video(tools, tmp_path):
    ev, _ = tools
    frames = {("a", 0): [T], ("a", 1): [T], ("b", 0): [T], ("b", 1): [T]}
    images, labels = dataset(tmp_path, frames)
    r = ev.evaluate(ByName({0: [T], 1: [], 2: [], 3: [T]}), images, labels)          # last frame of a, first frame of b
    assert r["missed_regions"] == 2 and r["miss_runs"] == 2 and r["longest_miss_run"] == 1 and r["videos"] == 2


def result(**kw):
    base = dict(missed_regions=10, coverage_mean=0.8, extra_per_image=0.2, longest_miss_run=4)
    base.update(kw)
    return base


def test_verdict_puts_misses_first(tools):
    ev, _ = tools
    ref = result()
    assert ev.verdict(result(missed_regions=6), ref)["result"] == "better"
    assert ev.verdict(result(coverage_mean=0.9), ref)["result"] == "better"
    assert ev.verdict(result(), ref)["result"] == "no_better"
    worse = ev.verdict(result(missed_regions=11, coverage_mean=0.99), ref)            # more coverage does not buy more misses
    assert worse["result"] == "worse" and "misses more" in worse["reasons"][0]
    assert ev.verdict(result(missed_regions=5, extra_per_image=1.0), ref)["result"] == "worse"          # floods the picture
    assert ev.verdict(result(missed_regions=5, extra_per_image=0.6), ref)["result"] == "better"         # within the allowance
    assert ev.verdict(result(missed_regions=9, longest_miss_run=9), ref)["result"] == "worse"           # fewer misses, but in one stretch


def test_split_note_only_trusts_unseen_videos(tools, tmp_path):
    ev, _ = tools
    assert ev.split_note(str(tmp_path))["split"] == "unknown"

    def note(**m):
        (tmp_path / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
        return ev.split_note(str(tmp_path))
    n = note(split="time_blocks", val_videos=[{"fingerprint": "a"}])
    assert not n["says_something_about_other_footage"] and n["unseen_videos"] == 0 and "trained on" in n["why"]
    n = note(split="holdout_videos", val_videos=[{"fingerprint": "a"}])
    assert not n["says_something_about_other_footage"] and n["unseen_videos"] == 1
    n = note(split="holdout_videos", val_videos=[{"fingerprint": c} for c in "abc"])
    assert n["says_something_about_other_footage"] and n["unseen_videos"] == 3


def test_whole_videos_or_time_blocks(tools):
    _, md = tools
    blocks = md.val_blocks(1000, 0.2)
    assert sum(e - s for s, e in blocks) == 200
    inside = blocks[0][0]
    assert md.split_for(inside, False, False, blocks) == "val" and md.split_for(0, False, False, blocks) == "train"
    assert md.split_for(inside, False, True, blocks) == "train"            # validation videos were named: this one is training, all of it
    assert md.split_for(0, True, True, blocks) == "val"


class OneBox:
    def detect(self, bgr):
        from src.detection import Det
        k = bgr.shape[1] / 640.0
        t = sum(1 << b for b in range(12) if bgr[int(5 * k):int(13 * k), int((5 + b * 10) * k):int((13 + b * 10) * k)].mean() > 127)
        x = 40 + (t % 100)                                                   # moves, so it is not a "static place"
        return [Det(float(x), 40.0, float(x + 60), 100.0, 0.9, "FAKE")]


def test_dataset_from_a_pair_records_the_split(tools, video, tmp_path):
    _, md = tools
    from src.pair_labels import compare, save_labels
    from src.pipeline import Config, Pipeline
    from src.video_io import probe_video
    cfg = Config(input=video, output=str(tmp_path / "cens.mp4"), points=None, work_dir=str(tmp_path / "work"), log_dir=str(tmp_path / "logs"),
                 chunk_size=40, analysis_width=320, preset="ultrafast", crf=18, block=32, mosaic_style="solid", det_expand=0.0, det_pad_px=0.0)
    assert Pipeline(cfg, None, OneBox()).run() == 0
    doc = compare(video, cfg.output, width=640, max_offset=0)
    labels = tmp_path / "labels"
    save_labels(str(labels / (doc["fingerprint"] + ".json")), doc)
    fp = probe_video(video).fingerprint

    assert md.main(["blocks", "--video", video, "--labels-dir", str(labels), "--every", "4"]) == 0
    base = os.path.join(os.environ["MOZ_DATA_DIR"], "training", "data")
    m = json.load(open(os.path.join(base, "blocks", "manifest.json"), encoding="utf-8"))
    assert m["split"] == "time_blocks" and m["counts"]["train"]["images"] > 0 and m["counts"]["val"]["images"] > 0
    assert [v["fingerprint"] for v in m["train_videos"]] == [fp] and [v["fingerprint"] for v in m["val_videos"]] == [fp]
    text = open(os.path.join(base, "blocks", "manifest.json"), encoding="utf-8").read()
    assert "synthetic" not in text and str(tmp_path) not in text             # fingerprints only

    assert md.main(["holdout", "--val-video", video, "--labels-dir", str(labels), "--every", "4"]) == 0
    m = json.load(open(os.path.join(base, "holdout", "manifest.json"), encoding="utf-8"))
    assert m["split"] == "holdout_videos" and m["counts"]["train"]["images"] == 0 and m["train_videos"] == []
    assert m["counts"]["val"]["images"] == len(os.listdir(os.path.join(base, "holdout", "images", "val"))) > 0
    names = os.listdir(os.path.join(base, "holdout", "images", "val"))
    assert all(n.startswith(fp[:12] + "_") for n in names)                   # the evaluation groups frames by this prefix
