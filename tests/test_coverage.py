"""Coverage summary: plain counting on hand-made per-chunk data."""
from src.coverage import summarize


def chunk(s, obj=None, det=None, det_filled=None, fc=None, n=10):
    return {"start": s, "n": n, "obj": obj or {}, "det": det or {}, "det_filled": det_filled or {}, "fc": fc or [0] * n}


def test_counts_sources_gaps_and_objects():
    c0 = chunk(0, obj={"1": [0, 0, 5, 5, 5, 0, 0, 5, 5, 5]}, det={"A": [0, 0, 1, 0, 0, 0, 0, 0, 1, 0]},
               det_filled={"A": [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]})
    c1 = chunk(10, obj={"1000": [7] * 10}, fc=[0, 0, 0, 0, 0, 0, 0, 0, 1, 2])
    out = summarize([c0, c1], 30, 10.0)
    assert out["frames_without_data"] == 10 and out["mosaic"]["frames"] == 16
    assert out["mosaic"]["first_frame"] == 2 and out["mosaic"]["gaps"] == 1 and out["mosaic"]["gap_frames"] == 2
    assert out["mosaic"]["longest_gaps"][0] == {"start_frame": 5, "start_s": 0.5, "frames": 2}
    s = out["sources"]
    assert s["frames_where_the_detector_saw_something"] == 2 and s["frames_with_a_detection_box"] == 3
    assert s["frames_covered_by_a_tracked_mask_only"] == 13 and s["frames_covered_by_a_detection_box_only"] == 0
    assert s["frames_with_a_conservative_region"] == 1 and s["frames_with_whole_frame_mosaic"] == 1
    o = out["objects"]
    assert o["1"]["started_from"] == "click" and o["1"]["frames"] == 6 and o["1"]["gaps"] == 1 and o["1"]["median_area_px"] == 5
    assert o["1"]["tracked_share_between_first_and_last"] == 0.75
    assert o["1000"]["started_from"] == "detection" and o["1000"]["frames"] == 10 and o["1000"]["gaps"] == 0
    d = out["detections"]["A"]
    assert d["frames_seen_by_the_model"] == 2 and d["frames_with_a_box"] == 3 and d["seen"]["gap_frames"] == 5


def test_empty_job():
    out = summarize([chunk(0)], 10, 30.0)
    assert out["mosaic"]["frames"] == 0 and out["objects"] == {} and out["detections"] == {} and "gaps" not in out["mosaic"]
