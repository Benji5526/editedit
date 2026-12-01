"""A tracked face covered only below (or above) the eyes, inside the tracked outline."""
import json
import os

import numpy as np

from helpers import ColorTracker, square_x
from src.face_region import HOLD_FRAMES, FaceCutter, eye_line, half_plane, pick_mark
from src.pipeline import Config, Pipeline
from src.points_io import PointsError, load_object_styles, normalize_styles, save_points
from src.video_io import FrameReader, probe_video


def mark(x1, y1, x2, y2, re, le, nose):
    return (x1, y1, x2, y2, re, le, 0.9, nose)


FRONT = mark(40, 30, 100, 110, (55, 60), (85, 60), (70, 80))          # upright face, eyes at y = 60, 30 px apart


def test_cut_below_and_above_the_eyes_inside_the_mask():
    mask = np.zeros((150, 150), bool)
    mask[30:110, 40:100] = True
    below, how = FaceCutter("face_below_eyes").cut(mask, [FRONT])
    assert how == "landmarks" and not below[:65].any() and below[75:110, 40:100].all() and not below[:, :40].any()
    above, _ = FaceCutter("face_above_eyes").cut(mask, [FRONT])
    assert above[30:50, 40:100].all() and not above[56:].any()
    assert not (below & above).any() and not (below | above)[52:68].any()        # a band around the eyes stays free


def test_cut_follows_a_head_lying_on_its_side():
    mask = np.zeros((150, 150), bool)
    mask[30:110, 30:120] = True
    side = mark(30, 30, 120, 110, (70, 55), (70, 85), (95, 70))        # eyes one above the other, nose to the right
    below, _ = FaceCutter("face_below_eyes").cut(mask, [side])
    assert not below[:, :75].any() and below[30:110, 85:120].all()     # "below the eyes" is the right part here
    _, u, v, _ = eye_line(side)
    assert abs(u[0]) < 1e-6 and v[0] > 0.99


def test_picks_the_face_on_the_mask_holds_the_last_eye_line_then_covers_all():
    mask = np.zeros((150, 300), bool)
    mask[30:110, 40:100] = True
    other = mark(200, 30, 260, 110, (215, 60), (245, 60), (230, 80))   # somebody else's face
    assert pick_mark([other, FRONT], mask) is FRONT and pick_mark([other], mask) is None
    c = FaceCutter("face_below_eyes")
    assert c.cut(mask, [other, FRONT])[1] == "landmarks"
    moved = np.zeros_like(mask)
    moved[40:120, 50:110] = True                                       # the face moved 10 px; no landmarks on this frame
    held, how = c.cut(moved, [other])
    assert how == "held" and not held[:75].any() and held[85:120, 50:110].all()          # the eye line moved along
    for _ in range(HOLD_FRAMES - 1):
        assert c.cut(moved, [])[1] == "held"
    whole, how = c.cut(moved, [])
    assert how == "whole" and (whole == moved).all()
    assert c.cut(np.zeros_like(mask), [FRONT])[1] == "empty"
    assert half_plane((20, 20), eye_line(FRONT), "face_above_eyes").sum() > 0


def test_region_is_a_per_object_setting_in_the_points_file(video, tmp_path):
    assert normalize_styles({3: {"region": "face_below_eyes"}}) == {3: {"region": "face_below_eyes"}}
    try:
        normalize_styles({3: {"region": "nose"}})
        raise AssertionError("an unknown region must be refused")
    except PointsError:
        pass
    p = str(tmp_path / "p.json")
    save_points(p, probe_video(video), [{"obj_id": 1, "frame_idx": 12, "x": 10, "y": 180, "label": 1}], styles={1: {"region": "face_above_eyes"}})
    assert load_object_styles(p) == {1: {"region": "face_above_eyes"}}


class SquareEyes:
    """Fake landmark finder: a 'face' on the magenta square with the eyes at y = 170 (full resolution), except on some frames."""

    def __init__(self, blind=()):
        self.blind = set(blind)

    def detect(self, bgr):
        k = bgr.shape[1] / 640.0
        t = sum(1 << b for b in range(12) if bgr[int(5 * k):int(13 * k), int((5 + b * 10) * k):int((13 + b * 10) * k)].mean() > 127)
        if t in self.blind:
            return []
        x = square_x(t) * k
        return [(x, 150 * k, x + 60 * k, 210 * k, (x + 18 * k, 170 * k), (x + 42 * k, 170 * k), 0.9, (x + 30 * k, 185 * k))]


def frames(path):
    with FrameReader(probe_video(path)) as r:
        return list(r)


def changed(out, src, t, y1, y2):
    x = square_x(t)
    return float(np.abs(out[t][y1:y2, x + 10:x + 50].astype(int) - src[t][y1:y2, x + 10:x + 50].astype(int)).mean()) > 20


def test_job_covers_only_the_part_below_the_eyes_of_the_clicked_face(video, tmp_path):
    src = frames(video)
    pts = str(tmp_path / "p.json")
    save_points(pts, probe_video(video), [{"obj_id": 1, "frame_idx": 12, "x": 10, "y": 180, "label": 1}], styles={1: {"region": "face_below_eyes"}})
    cfg = Config(input=video, output=str(tmp_path / "out.mp4"), points=pts, work_dir=str(tmp_path / "work"), log_dir=str(tmp_path / "logs"),
                 chunk_size=40, analysis_width=320, preset="ultrafast", crf=18, block=32, mosaic_style="solid", fail_closed=False,
                 mask_pad_px=0, temporal_radius=0, extra={"keep_temp": True})
    blind = range(100, 100 + HOLD_FRAMES + 6)
    assert Pipeline(cfg, ColorTracker((180, 320)), None, landmarks=SquareEyes(blind)).run() in (0, 2)
    out = frames(cfg.output)
    for t in (30, 50, 95, 130):
        assert not changed(out, src, t, 152, 172) and changed(out, src, t, 186, 208), t      # eyes and above: untouched; below: covered
    assert not changed(out, src, 105, 152, 172)                          # no landmarks for a few frames: the last eye line is held
    assert changed(out, src, 100 + HOLD_FRAMES + 3, 152, 172)            # longer than the hold: the whole face is covered
    events = json.load(open(os.path.join(cfg.log_dir, "synthetic_review.json"), encoding="utf-8"))["events"]
    missing = [e["frame"] for e in events if e["type"] == "face_landmarks_missing"]
    assert missing and min(missing) == 100 + HOLD_FRAMES and max(missing) == 100 + HOLD_FRAMES + 5

    # without a landmark model the object is covered as a whole (never less)
    cfg2 = Config(**{**cfg.__dict__, "output": str(tmp_path / "out2.mp4"), "work_dir": str(tmp_path / "work2")})
    assert Pipeline(cfg2, ColorTracker((180, 320)), None).run() in (0, 2)
    assert changed(frames(cfg2.output), src, 30, 152, 172)
