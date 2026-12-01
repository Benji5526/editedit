"""Part of a tracked face: keep only what lies below (or above) the eyes of that person, inside the tracked outline.

The user clicks a person's face, SAM 2 follows it, and that object carries the rule "below the eyes only". Then, per frame:
    mask of the object (the outline of the face)  AND  the half of the picture on the nose side of the eye line
The eye line comes from the face landmark model (eyes and nose of every face in the frame); the face that belongs to the object
is the one whose box sits on the object's mask. The cut runs along the line through the eyes, so it follows a tilted head, and
starts 0.3 x the eye distance away from the eyes so they stay visible.

No landmarks for that face on a frame (profile, hand in front, tiny): the last eye line is kept for a few frames, moved along
with the mask. After that the whole mask is covered and the frame is flagged - covering too much is the safe side."""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

REGIONS = ("face_below_eyes", "face_above_eyes")
HOLD_FRAMES = 15           # keep the last eye line this many frames without landmarks before falling back to the whole mask
EYE_MARGIN = 0.3           # distance from the eye line, in eye distances


def mask_box(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def pick_mark(marks, mask: np.ndarray):
    """The landmark face that belongs to this mask: the one whose box covers most mask pixels (at least a fifth of its box)."""
    best, best_v = None, 0.0
    h, w = mask.shape
    for m in marks or []:
        x1, y1, x2, y2 = max(0, int(m[0])), max(0, int(m[1])), min(w, int(np.ceil(m[2]))), min(h, int(np.ceil(m[3])))
        if x2 <= x1 or y2 <= y1:
            continue
        inside = float(mask[y1:y2, x1:x2].sum())
        if inside / ((x2 - x1) * (y2 - y1)) >= 0.2 and inside > best_v:
            best, best_v = m, inside
    return best


def eye_line(mark) -> tuple:
    """(mid, along, towards_chin, eye_distance) of a landmark face. `towards_chin` is perpendicular to the eye line, on the
    side of the nose."""
    re, le = np.array(mark[4], float), np.array(mark[5], float)
    mid = (re + le) / 2
    iod = max(1.0, float(np.hypot(*(le - re))))
    u = (le - re) / iod
    v = np.array([-u[1], u[0]])
    nose = np.array(mark[7], float) if len(mark) > 7 else mid + np.array([0.0, 1.0])
    if float(np.dot(nose - mid, v)) < 0:
        v = -v
    bw, bh = mark[2] - mark[0], mark[3] - mark[1]
    return mid, u, v, max(iod, 0.45 * min(bw, bh))        # a turned head shortens the eye distance: do not shrink with it


def half_plane(shape, line: tuple, region: str) -> np.ndarray:
    """Bool mask of the side of the eye line that is to be covered."""
    mid, u, v, size = line
    far = 4.0 * max(shape)
    if region == "face_below_eyes":
        a, b = EYE_MARGIN * size, far
    else:
        a, b = -far, -EYE_MARGIN * size
    poly = np.array([mid - far * u + a * v, mid + far * u + a * v, mid + far * u + b * v, mid - far * u + b * v])
    out = np.zeros(shape, np.uint8)
    cv2.fillPoly(out, [np.round(poly).astype(np.int32)], 1)
    return out.astype(bool)


class FaceCutter:
    """Cuts the masks of one object, frame after frame (remembers the last eye line for the hold)."""

    def __init__(self, region: str):
        if region not in REGIONS:
            raise ValueError(f"unknown face region {region!r}; choose one of {REGIONS}")
        self.region = region
        self._last = None          # (line, mask centre) of the last frame with landmarks
        self._age = 0

    def cut(self, mask: np.ndarray, marks) -> Tuple[np.ndarray, str]:
        """Returns (mask to cover, how the eye line was found): "landmarks", "held" (last eye line, moved with the mask) or
        "whole" (no eye line: the whole mask is covered). An empty mask stays empty ("empty")."""
        box = mask_box(mask)
        if box is None:
            return mask, "empty"
        centre = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        m = pick_mark(marks, mask)
        if m is not None:
            line = eye_line(m)
            self._last, self._age = (line, centre), 0
            return mask & half_plane(mask.shape, line, self.region), "landmarks"
        if self._last is not None and self._age < HOLD_FRAMES:
            self._age += 1
            (mid, u, v, size), c0 = self._last
            return mask & half_plane(mask.shape, (mid + (centre - c0), u, v, size), self.region), "held"
        return mask, "whole"
