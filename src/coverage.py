"""Numbers about what a job covered, written next to the review log as <name>_coverage.json.

The review log lists events (something was lost, something jumped). This file answers the plain questions instead: on how
many frames was there a mosaic at all, where are the gaps, how long did each tracked object last, how often did the detector
see something and how often did only the tracker cover it. It is made from the same per-frame data the renderer used (after
exclusions), holds no pixels and no file names, and is what a reviewer - or a coding agent that must not open the footage -
reads to judge a run.

Limits: "covered" means a region was applied on that frame, not that the region was in the right place or large enough.
Mask areas are in analysis-frame pixels. The +-temporal_radius union of neighbouring masks is not counted."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .tracking import unpack_mask

VERSION = 1


def chunk_coverage(s: int, n: int, packed: Dict[int, Sequence], filled: Sequence, fc_regions: Sequence, fc_full: Sequence,
                   shape) -> dict:
    """Per-frame facts of one chunk: mask area per object, detection boxes per class (seen by the model / synthesised by
    gap filling and holds), conservative regions (1) or whole-frame mosaic (2)."""
    obj = {}
    for oid, seq in packed.items():
        areas = [int(unpack_mask(pm, shape).sum()) if pm is not None else 0 for pm in seq]
        if any(areas):
            obj[str(oid)] = areas
    det: Dict[str, List[int]] = {}
    det_filled: Dict[str, List[int]] = {}
    for i, ds in enumerate(filled):
        for d in ds:
            (det_filled if d.filled else det).setdefault(d.cls, [0] * n)[i] += 1
    fc = [2 if fc_full[i] else (1 if fc_regions[i] else 0) for i in range(n)]
    return {"start": int(s), "n": int(n), "obj": obj, "det": det, "det_filled": det_filled, "fc": fc}


def job_coverage(job_dir: str, exclusions: Optional[list] = None, auto_base: int = 1000) -> dict:
    """Summary for a kept job folder (job.json + mask caches), without the video and without running anything: for jobs made
    before the summary existed, or whose source file has moved. Chunks without a mask cache count as frames_without_data."""
    import json
    import os

    from .detection import Det
    from .exclusions import apply_to_chunk
    from .mask_cache import load_chunk_cache

    with open(os.path.join(job_dir, "job.json"), encoding="utf-8") as f:
        job = json.load(f)
    inp, (aw, ah) = job["input"], job["analysis_size"]
    sx, sy = aw / inp["width"], ah / inp["height"]
    chunks = []
    for key in sorted(job.get("chunks", {}), key=int):
        ci = int(key)
        try:
            with open(os.path.join(job_dir, f"qc_{ci:05d}.json"), encoding="utf-8") as f:
                cov = json.load(f).get("coverage")
            if cov is None or exclusions is not None:
                c = load_chunk_cache(job_dir, ci)
                meta = c["meta"]
                s0, n0, shape = meta["start"], meta["end"] - meta["start"], tuple(meta["shape"])
                packed, filled, fcr = apply_to_chunk(
                    exclusions or [], s0, c["packed"], [[Det(**d) for d in ds] for ds in meta["filled"]],
                    [[tuple(r) for r in rs] for rs in meta["fc_regions"]], meta["fc_reason"], shape, sx, sy, auto_base)
                cov = chunk_coverage(s0, n0, packed, filled, fcr, meta["fc_full"], shape)
            chunks.append(cov)
        except (OSError, ValueError, KeyError):
            continue
    out = summarize(chunks, int(job["total_frames"]), float(inp["fps"]), auto_base)
    out.update(fingerprint=inp.get("fingerprint"), run_id=job.get("run_id"), from_job_folder=True)
    return out


def _runs(flags: Sequence[bool], value: bool = True) -> List[tuple]:
    out, a = [], None
    for i, x in enumerate(list(flags) + [not value]):
        if bool(x) == value and a is None:
            a = i
        elif bool(x) != value and a is not None:
            out.append((a, i - 1))
            a = None
    return out


def _gaps(flags: Sequence[bool], known: Sequence[bool], fps: float, top: int = 10) -> Optional[dict]:
    """Gaps between the first and the last frame where `flags` is set (frames without data are not counted as gaps)."""
    idx = [i for i, x in enumerate(flags) if x]
    if not idx:
        return None
    first, last = idx[0], idx[-1]
    inner = [bool(flags[i]) or not known[i] for i in range(first, last + 1)]
    gaps = [(a + first, b + first) for a, b in _runs(inner, False)]
    longest = sorted(gaps, key=lambda g: g[0] - g[1])[:top]
    return {"first_frame": first, "last_frame": last, "first_s": round(first / fps, 2), "last_s": round(last / fps, 2),
            "gaps": len(gaps), "gap_frames": sum(b - a + 1 for a, b in gaps),
            "longest_gaps": [{"start_frame": a, "start_s": round(a / fps, 2), "frames": b - a + 1} for a, b in longest]}


def summarize(chunks: Sequence[dict], total: int, fps: float, auto_base: int = 1000) -> dict:
    """Whole-job summary from the per-chunk data (chunks without data - made before this existed and not in the mask cache
    any more - are reported as frames_without_data and left out of every count)."""
    known = [False] * total
    fc = [0] * total
    obj: Dict[str, List[int]] = {}
    det: Dict[str, List[int]] = {}
    det_filled: Dict[str, List[int]] = {}
    for c in chunks:
        s, n = c["start"], c["n"]
        for i in range(n):
            if 0 <= s + i < total:
                known[s + i] = True
                fc[s + i] = c["fc"][i]
        for key, store in (("obj", obj), ("det", det), ("det_filled", det_filled)):
            for name, vals in c.get(key, {}).items():
                arr = store.setdefault(str(name), [0] * total)
                for i, v in enumerate(vals):
                    if 0 <= s + i < total:
                        arr[s + i] = v
    n_known = sum(known)
    any_obj = [any(a[f] > 0 for a in obj.values()) for f in range(total)]
    any_det = [any(a[f] > 0 for a in det.values()) for f in range(total)]              # the model saw something
    any_box = [any_det[f] or any(a[f] > 0 for a in det_filled.values()) for f in range(total)]   # incl. gap filling and holds
    covered = [any_obj[f] or any_box[f] or fc[f] > 0 for f in range(total)]
    out = {
        "version": VERSION, "frames": total, "fps": round(fps, 3), "frames_without_data": total - n_known,
        "mosaic": {"frames": sum(covered), "share": round(sum(covered) / n_known, 4) if n_known else None,
                   **(_gaps(covered, known, fps) or {})},
        "sources": {
            "frames_with_a_tracked_mask": sum(any_obj), "frames_with_a_detection_box": sum(any_box),
            "frames_where_the_detector_saw_something": sum(any_det),
            "frames_covered_by_a_tracked_mask_only": sum(1 for f in range(total) if any_obj[f] and not any_box[f]),
            "frames_covered_by_a_detection_box_only": sum(1 for f in range(total) if any_box[f] and not any_obj[f]),
            "frames_covered_by_a_conservative_region_only": sum(1 for f in range(total) if fc[f] > 0 and not any_obj[f] and not any_box[f]),
            "frames_with_a_conservative_region": sum(1 for v in fc if v == 1), "frames_with_whole_frame_mosaic": sum(1 for v in fc if v == 2)},
        "objects": {}, "detections": {},
    }
    for name, areas in sorted(obj.items(), key=lambda kv: int(kv[0])):
        has = [a > 0 for a in areas]
        vals = sorted(a for a in areas if a > 0)
        g = _gaps(has, known, fps) or {}
        out["objects"][name] = {"started_from": "detection" if int(name) >= auto_base else "click", "frames": sum(has),
                                "tracked_share_between_first_and_last": round(sum(has) / (g["last_frame"] - g["first_frame"] + 1), 4) if g else None,
                                "median_area_px": vals[len(vals) // 2] if vals else 0, **g}
    for name in sorted(set(det) | set(det_filled)):
        seen = [v > 0 for v in det.get(name, [0] * total)]
        box = [seen[f] or det_filled.get(name, [0] * total)[f] > 0 for f in range(total)]
        out["detections"][name] = {"frames_seen_by_the_model": sum(seen), "frames_with_a_box": sum(box),
                                   "seen": _gaps(seen, known, fps), "with_box": _gaps(box, known, fps)}
    return out
