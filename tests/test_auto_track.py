"""--auto-track: detections start tracker objects and keep them anchored, so the region stays covered between detections
(colour-threshold tracker stand-in, fake detector that only fires on some frames)."""
import glob
import json
import os

import numpy as np

from helpers import ColorTracker, square_x
from src.detection import Det
from src.mask_cache import JobMasks
from src.pipeline import AUTO_BASE, Config, Pipeline
from src.video_io import FrameReader, probe_video

CS = 40


class Flicker:
    """A box on the magenta square, but only on every 10th frame (analysis frames are 320 wide: half the video's size)."""

    def detect(self, bgr):
        k = bgr.shape[1] / 640.0
        t = sum(1 << b for b in range(12) if bgr[int(5 * k):int(13 * k), int((5 + b * 10) * k):int((13 + b * 10) * k)].mean() > 127)
        if t % 10 or not (20 <= t < 70 or 90 <= t < 130):
            return []
        x = square_x(t) * k
        return [Det(x, 150 * k, x + 60 * k, 210 * k, 0.9, "FAKE")]


def frames(path):
    with FrameReader(probe_video(path)) as r:
        return list(r)


def cfg_for(tmp, video, name, auto, **extra):
    return Config(input=video, output=str(tmp / name), points=None, work_dir=str(tmp / ("work_" + name)), log_dir=str(tmp / "logs"),
                  chunk_size=CS, analysis_width=320, preset="ultrafast", crf=18, block=32, mosaic_style="solid", fail_closed=False,
                  det_fill_gap=0, det_hold=0, det_lost_hold=0, mask_pad_px=0, temporal_radius=0,
                  extra={"keep_temp": True, "auto_track": auto, **extra})


def covered(out, src, t):
    x = square_x(t)
    return float(np.abs(out[t][160:200, x + 10:x + 50].astype(int) - src[t][160:200, x + 10:x + 50].astype(int)).mean()) > 20


def test_region_stays_covered_between_detections(video, tmp_path):
    src = frames(video)
    plain = cfg_for(tmp_path, video, "plain.mp4", False)
    assert Pipeline(plain, ColorTracker((180, 320)), Flicker()).run() == 0
    a = frames(plain.output)
    assert covered(a, src, 30) and not covered(a, src, 35) and not covered(a, src, 47)      # detector only: flickers

    auto = cfg_for(tmp_path, video, "auto.mp4", True)
    tracker = ColorTracker((180, 320))
    assert Pipeline(auto, tracker, Flicker()).run() in (0, 2)
    b = frames(auto.output)
    assert not covered(b, src, 15)                                       # before the first detection nothing is known
    assert all(covered(b, src, t) for t in (20, 25, 35, 47, 55, 69))     # from the first detection on, also between detections
    assert all(covered(b, src, t) for t in (90, 95, 107, 125, 140))      # found again after the hidden stretch, and followed on
    # the first init is a box prompt from the detection; later chunks continue from the carried mask
    kinds = [k[2] for c in tracker.calls for k in c["inits"]]
    assert kinds[0] == "detection" and "carry" in kinds
    jm = JobMasks(glob.glob(os.path.join(auto.work_dir, "*"))[0])
    fr = jm.frame(47)
    assert list(fr["masks"]) == [AUTO_BASE] and fr["masks"][AUTO_BASE].any() and fr["boxes"] == []
    state = json.load(open(sorted(glob.glob(os.path.join(glob.glob(os.path.join(auto.work_dir, "*"))[0], "state_*.json")))[-1], encoding="utf-8"))
    assert str(AUTO_BASE) in state["auto_tracks"] and len(state["auto_tracks"]) <= 2     # re-found after the hidden stretch: may be a new object


def test_excluded_detection_takes_its_tracked_mask_along_on_a_render_only_rerun(video, tmp_path):
    src = frames(video)
    auto = cfg_for(tmp_path, video, "auto.mp4", True)
    assert Pipeline(auto, ColorTracker((180, 320)), Flicker()).run() in (0, 2)
    ex = [{"frame_start": 20, "frame_end": 60, "box": [0, 100, 640, 260]}]
    again = cfg_for(tmp_path, video, "auto.mp4", True, det_exclusions=ex)
    again.resume = True

    class Never:
        def detect(self, bgr):
            raise AssertionError("the detector must not run again")

    class NoTrack(ColorTracker):
        def track_chunk(self, *a, **k):
            raise AssertionError("the tracker must not run again")
    assert Pipeline(again, NoTrack((180, 320)), Never()).run() in (0, 2)
    c = frames(again.output)
    assert not covered(c, src, 30) and not covered(c, src, 47)           # excluded range: neither box nor tracked mask
    assert covered(c, src, 65) and covered(c, src, 107)                  # outside the range: still covered


def test_coverage_summary_tells_what_the_tracker_added(video, tmp_path):
    plain = cfg_for(tmp_path, video, "plain.mp4", False)
    assert Pipeline(plain, ColorTracker((180, 320)), Flicker()).run() == 0
    a = json.load(open(os.path.join(plain.log_dir, "synthetic_coverage.json"), encoding="utf-8"))
    assert a["frames"] == 160 and a["frames_without_data"] == 0 and a["objects"] == {}
    assert a["mosaic"]["frames"] == 9 and a["sources"]["frames_where_the_detector_saw_something"] == 9      # every 10th frame only
    assert a["mosaic"]["gaps"] == 8 and a["detections"]["FAKE"]["seen"]["first_frame"] == 20
    text = open(os.path.join(plain.log_dir, "synthetic_coverage.json"), encoding="utf-8").read()
    assert "synthetic" not in text and str(tmp_path) not in text                 # no file names or paths, only the fingerprint

    auto = cfg_for(tmp_path, video, "auto.mp4", True)
    assert Pipeline(auto, ColorTracker((180, 320)), Flicker()).run() in (0, 2)
    b = json.load(open(os.path.join(auto.log_dir, "synthetic_coverage.json"), encoding="utf-8"))
    o = b["objects"][str(AUTO_BASE)]
    assert o["started_from"] == "detection" and o["first_frame"] == 20 and o["frames"] > 100
    assert b["mosaic"]["frames"] > 100 and b["sources"]["frames_covered_by_a_tracked_mask_only"] > 90
    assert b["mosaic"]["gaps"] <= 2                                              # only the stretch where the square is hidden
    st = json.load(open(os.path.join(auto.log_dir, "synthetic_status.json"), encoding="utf-8"))
    assert st["coverage_summary"].endswith("synthetic_coverage.json")


def test_summary_from_a_kept_job_folder_matches_the_one_written_by_the_job(video, tmp_path):
    from src.coverage import job_coverage
    auto = cfg_for(tmp_path, video, "auto.mp4", True)
    assert Pipeline(auto, ColorTracker((180, 320)), Flicker()).run() in (0, 2)
    written = json.load(open(os.path.join(auto.log_dir, "synthetic_coverage.json"), encoding="utf-8"))
    job_dir = glob.glob(os.path.join(auto.work_dir, "*"))[0]
    again = job_coverage(job_dir)
    for key in ("frames", "mosaic", "sources", "objects", "detections"):
        assert again[key] == written[key], key
    ex = [{"frame_start": 20, "frame_end": 60, "box": [0, 100, 640, 260]}]           # with an exclusion: fewer covered frames
    less = job_coverage(job_dir, ex)
    assert less["mosaic"]["frames"] < written["mosaic"]["frames"] and less["mosaic"]["first_frame"] > 60
