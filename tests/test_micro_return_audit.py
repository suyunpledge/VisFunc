import numpy as np

from bench.micro_return_audit import displaced_hits, on_return, score_events, summarize


def test_displacement_control_drops_missing_and_out_of_view_points():
    mask = np.zeros((640, 640), np.uint16)
    mask[10, 16] = 2003
    points = np.array([[0, 10], [np.nan, np.nan], [639, 10]])
    assert displaced_hits(points, mask, 2003, (640, 640), 1000) == [1, 0, 0, 0, 0, 0, 0, 0]


def test_return_requires_measured_absence_and_continuous_reconnection_keeps_one_identity():
    p = 2003
    labels = np.array(
        [
            [p, -1, p, p, p],
            [-1, -1, 0, -1, -1],
            [p, p, p, p, p],
            [p, p, p, 2001, -1],
            [p, p, p, p, p],
        ]
    )
    rows = on_return(labels, p, 0, 2)
    assert rows["first"].tolist() == [0, 1, 2, 3, 4]
    assert rows["confirmed"].tolist() == [0, 1]
    assert rows["continuous"].tolist() == [0]


def test_tiny_event_selection_losses_are_distinct_from_acquisition_misses():
    mask = np.zeros((640, 640), np.uint16)
    mask[:4, :4] = 2003
    masks = [mask, np.zeros_like(mask), mask, mask]
    case = {"frame_ids": [3, 4, 5, 6], "disappearances": [[2000, 2003, 3, 5]]}
    labels = np.array([[2003, 0], [-1, -1], [2003, 0], [2003, 0]])
    observed = score_events(
        labels, {"selected": labels[:, 1:], "same_pool_v6_order": labels[:, :1]}, masks, case
    )
    missing = score_events(labels[:, 1:], {"selected": labels[:, 1:]}, masks, case)
    totals = summarize({"a": {"events": observed}, "b": {"events": missing}})
    assert totals["smallest"] == totals["all"]
    assert totals["all"]["events"] == 2
    assert totals["all"]["first_selection_loss"] == totals["all"]["first_acquisition_miss"] == 1
    assert totals["all"]["pool_confirmed"] == 1 and totals["all"]["export_confirmed"] == 0
    assert totals["all"]["same_pool_v6_order_continuous"] == 1


def test_final_sample_only_can_hit_but_cannot_confirm_a_second_observation():
    p = 2002
    rows = on_return(np.array([[p], [-1], [p]]), p, 0, 2)
    assert rows["first"].tolist() == rows["continuous"].tolist() == [0]
    assert rows["confirmed"].tolist() == []
