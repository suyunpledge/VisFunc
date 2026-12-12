import numpy as np

from bench.foreground_anchor_audit import return_sizes, summarize
from bench.foreground_pool_audit import event_counts, mask_labels
from bench.pure_parts_eval import mask_instance


def test_pool_uses_the_same_quantized_pixel_lookup_as_the_submitted_anchors():
    coords = np.array([[[0.1, 0.2], [4.49, 1.25], [4.71, 2.4], [np.nan, np.nan]]], np.float32)
    size = np.asarray([6, 3])
    mask = np.arange(45, dtype=np.uint16).reshape(5, 9)
    expected = [
        mask_instance(np.rint(xy * (1000 / size)), mask, size, 1000) for xy in coords[0, :3]
    ]
    assert mask_labels(coords, [mask], size, 1000).tolist() == [[*expected, -1]]


def test_pool_counts_do_not_stitch_separate_start_and_return_anchors():
    p = 2001
    labels = np.array([[p, p, -1, p], [-1, -1, -1, 0], [p, -1, p, p], [p, p, p, p]])
    [result] = event_counts(labels, [0, 1, 2, 3], [[2000, p, 0, 2]])
    assert (result["first"], result["both_boundaries"], result["continuous"]) == (3, 1, 1)


def test_subpixel_return_can_miss_every_analysis_pixel_centre():
    mask = np.zeros((8, 8), np.uint16)
    mask[2, 2] = 2001
    assert return_sizes([mask], [10], [[2000, 2001, 7, 10]], (4, 4)) == [
        {
            "person": 2001,
            "first_return": 10,
            "source_mask_pixels": 1,
            "analysis_centres_on_person": 0,
        }
    ]


def test_slot_counts_are_disjoint_and_overlap_is_not_counted_as_background():
    paths = [
        [None, 0, 0],
        [None, 10000, 0],
        [2001, 0, 0],
        [2001, 0, 2001],
        [2001, 0, 2002],
    ]
    counts, _ = summarize(paths, [0, 1, 2], [])
    assert counts == {
        "slots": 5,
        "events": 0,
        "outside_all_people": 1,
        "no_person_includes_ignored": 1,
        "one_person_sample": 1,
        "same_person_repeated": 1,
        "multiple_people": 1,
    }


def test_first_and_final_must_be_on_same_slot_with_no_false_gap_measurement_or_switch():
    p = 2001
    paths = [
        [p, None, p, p, None],
        [p, None, None, p, p],
        [p, 0, p, p, p],
        [p, None, p, 2002, p],
        [p, None, p, None, p],
        [p, None, p, p, p],
    ]
    counts, events = summarize(paths, [10, 11, 12, 13, 14], [[2002, p, 10, 12]])
    assert counts["same_slot_boundaries_and_final"] == counts["same_slot_every_return_frame"] == 1
    assert events[0]["boundaries_and_final_slots"] == [4, 5]
    assert events[0]["every_return_frame_slots"] == [5]
