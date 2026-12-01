"""Compare detector models on the validation part of a dataset, the way the mosaic app would use them.

    python training/evaluate.py NAME MODEL.onnx [MODEL2.onnx ...] [--standard] [--threshold 0.25] [--max-extra 0.5]

Each model is run through the app's own detector code (src/detection.py), so thresholds, tiling and box handling are the same
as in a real job. --standard adds the NudeNet model that ships with the app as the reference; without it the first model is
the reference. For every model, in the order that matters:

  missed_regions      labelled regions that no detection touches: what would stay uncovered
  coverage            how much of each labelled region the detections cover once the app has grown the boxes
                      (--grow, default the app's 0.25 per side): mean, and how many regions are covered less than 90 %
  extra_boxes         detections that touch no labelled region: what would be covered needlessly
  miss_runs           labelled frames in a row (per video, in the order of the frames) where something was missed. One long run
                      is a visible stretch without mosaic; the same number of scattered single misses is flicker
  ms_per_image        detector time per image on this machine

A candidate is only called better when it misses no more than the reference, covers no less (within 1 %) and its extra boxes
stay within --max-extra per image above the reference. mAP is not used: it rewards tidy boxes, and a tidy box is not the goal.

What the numbers can and cannot say: they describe THIS validation set. With a dataset split by time blocks (see
make_dataset.py) the validation frames come from the same videos as the training frames, so the result says nothing about other
footage - the report states which kind of split it was and how many unseen videos it had."""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

from common import DATA_DIR

from src.detection import NudenetDetector  # noqa: E402

MIN_HOLDOUT_VIDEOS = 3          # fewer unseen videos than this: no statement about footage in general


def touches(a, b) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def grow(b, frac: float):
    w, h = b[2] - b[0], b[3] - b[1]
    return (b[0] - frac * w, b[1] - frac * h, b[2] + frac * w, b[3] + frac * h)


def covered_share(truth, boxes) -> float:
    """Share of the truth box that lies inside the union of the boxes."""
    x1, y1, x2, y2 = (int(round(v)) for v in truth)
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    m = np.zeros((h, w), bool)
    for b in boxes:
        a0, b0 = max(0, int(np.floor(b[0])) - x1), max(0, int(np.floor(b[1])) - y1)
        a1, b1 = min(w, int(np.ceil(b[2])) - x1), min(h, int(np.ceil(b[3])) - y1)
        if a1 > a0 and b1 > b0:
            m[b0:b1, a0:a1] = True
    return float(m.mean())


def read_truth(label_path: str, w: int, h: int) -> list:
    truth = []
    if os.path.isfile(label_path):
        for line in open(label_path, encoding="utf-8").read().split("\n"):
            p = line.split()
            if len(p) == 5:
                cx, cy, bw, bh = (float(v) for v in p[1:])
                truth.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return truth


def _runs(flags) -> list:
    out, n = [], 0
    for x in list(flags) + [False]:
        if x:
            n += 1
        elif n:
            out.append(n)
            n = 0
    return out


def evaluate(detector, images_dir: str, labels_dir: str, grow_frac: float = 0.25) -> dict:
    """detector: anything with detect(bgr) -> boxes with .box. File names are <video>_<frame>.jpg (make_dataset.py)."""
    regions = missed = extra = boxes = images = 0
    shares, seconds = [], 0.0
    per_video = {}
    for path in sorted(glob.glob(os.path.join(images_dir, "*.jpg"))):
        img = cv2.imread(path)
        h, w = img.shape[:2]
        stem = os.path.splitext(os.path.basename(path))[0]
        truth = read_truth(os.path.join(labels_dir, stem + ".txt"), w, h)
        t0 = time.perf_counter()
        dets = [tuple(d.box) for d in detector.detect(img)]
        seconds += time.perf_counter() - t0
        grown = [grow(d, grow_frac) for d in dets]
        images += 1
        regions += len(truth)
        boxes += len(dets)
        miss_here = [t for t in truth if not any(touches(t, d) for d in dets)]
        missed += len(miss_here)
        extra += sum(1 for d in dets if not any(touches(t, d) for t in truth))
        shares += [covered_share(t, grown) for t in truth]
        if truth:
            video, _, frame = stem.rpartition("_")
            per_video.setdefault(video, []).append((int(frame) if frame.isdigit() else images, bool(miss_here)))
    runs = [r for v in per_video.values() for r in _runs(flag for _, flag in sorted(v))]
    return {"images": images, "videos": len(per_video), "regions": regions,
            "missed_regions": missed, "missed_share": round(missed / regions, 4) if regions else None,
            "coverage_mean": round(float(np.mean(shares)), 4) if shares else None,
            "regions_covered_under_90pct": sum(1 for s in shares if s < 0.9),
            "detections": boxes, "extra_boxes": extra, "extra_per_image": round(extra / images, 3) if images else None,
            "miss_runs": len(runs), "longest_miss_run": max(runs) if runs else 0, "frames_with_a_miss": sum(runs),
            "ms_per_image": round(1000 * seconds / images, 1) if images else None}


def verdict(candidate: dict, reference: dict, max_extra: float = 0.5, tolerance: float = 0.01) -> dict:
    """Is the candidate better than the reference on this validation set? Missing fewer comes first; nothing else can make up
    for missing more."""
    reasons = []
    if candidate["missed_regions"] > reference["missed_regions"]:
        reasons.append(f"misses more regions ({candidate['missed_regions']} > {reference['missed_regions']})")
    if candidate["longest_miss_run"] > reference["longest_miss_run"]:
        reasons.append(f"longer stretch with a miss ({candidate['longest_miss_run']} > {reference['longest_miss_run']} labelled frames in a row)")
    c, r = candidate["coverage_mean"], reference["coverage_mean"]
    if c is not None and r is not None and c < r - tolerance:
        reasons.append(f"covers less of the regions ({c} < {r})")
    ce, re_ = candidate["extra_per_image"] or 0.0, reference["extra_per_image"] or 0.0
    if ce > re_ + max_extra:
        reasons.append(f"too many extra boxes ({ce} per image, reference {re_}, allowed +{max_extra})")
    improved = (candidate["missed_regions"] < reference["missed_regions"]
                or (c is not None and r is not None and c > r + tolerance)
                or candidate["longest_miss_run"] < reference["longest_miss_run"])
    if reasons:
        return {"result": "worse", "reasons": reasons}
    if not improved:
        return {"result": "no_better", "reasons": ["no fewer misses, no more coverage, no shorter miss runs"]}
    return {"result": "better", "reasons": []}


def split_note(dataset_dir: str) -> dict:
    """What kind of validation set this is (manifest.json of make_dataset.py) and what may be concluded from it."""
    try:
        with open(os.path.join(dataset_dir, "manifest.json"), encoding="utf-8") as f:
            m = json.load(f)
    except (OSError, ValueError):
        return {"split": "unknown", "unseen_videos": 0, "says_something_about_other_footage": False,
                "why": "no manifest.json: made before the split was recorded"}
    n = len(m.get("val_videos", [])) if m.get("split") == "holdout_videos" else 0
    ok = n >= MIN_HOLDOUT_VIDEOS
    why = ("validation frames come from the videos the model was trained on" if m.get("split") != "holdout_videos" else
           f"only {n} unseen video(s); at least {MIN_HOLDOUT_VIDEOS} are needed before saying anything general" if not ok else
           f"{n} videos the model has never seen")
    return {"split": m.get("split"), "unseen_videos": n, "says_something_about_other_footage": ok, "why": why}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("models", nargs="*")
    ap.add_argument("--standard", action="store_true")
    ap.add_argument("--standard-model", help="another NudeNet onnx for --standard (e.g. models/640m.onnx)")
    ap.add_argument("--standard-res", type=int, default=320)
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--grow", type=float, default=0.25, help="box growth per side before measuring coverage (the app's --det-expand)")
    ap.add_argument("--max-extra", type=float, default=0.5, help="extra boxes per image a candidate may have above the reference")
    ap.add_argument("--device", default="auto")
    ap.add_argument("-o", "--output", help="also write the report to this JSON file")
    a = ap.parse_args(argv)
    base = os.path.join(DATA_DIR, a.name)
    images, labels = os.path.join(base, "images", "val"), os.path.join(base, "labels", "val")
    if not glob.glob(os.path.join(images, "*.jpg")):
        raise SystemExit(f"no validation images in {images}")
    results = {}
    if a.standard:
        det = NudenetDetector(a.threshold, model_path=a.standard_model, resolution=a.standard_res, device=a.device)
        results["standard NudeNet" + (f" ({os.path.basename(a.standard_model)})" if a.standard_model else "")] = evaluate(det, images, labels, a.grow)
    for m in a.models:
        det = NudenetDetector(a.threshold, model_path=m, device=a.device)
        results[os.path.basename(os.path.dirname(os.path.abspath(m))) + "/" + os.path.basename(m)] = evaluate(det, images, labels, a.grow)
    names = list(results)
    report = {"dataset": a.name, "validation": split_note(base), "threshold": a.threshold, "grow": a.grow, "reference": names[0] if names else None,
              "models": results,
              "verdicts": {n: verdict(results[n], results[names[0]], a.max_extra) for n in names[1:]}}
    text = json.dumps(report, indent=1, ensure_ascii=False)
    print(text)
    if a.output:
        os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
