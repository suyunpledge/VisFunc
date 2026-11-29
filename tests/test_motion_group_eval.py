import numpy as np

from bench.motion_group_eval import audit


def test_coverage_and_reconnections_are_scored_against_identity_not_class():
    masks = [np.zeros((10, 10), dtype=np.uint8) for _ in range(3)]
    for i, mask in enumerate(masks):
        mask[6, 6] = 2
        if i != 1:
            mask[2, 2] = 1

    a, b = [200, 200], [600, 600]
    packet = {
        "parts": {
            "xy_scale": 1000,
            "analysis_size": [10, 10],
            "parts": [[0, [], a, [a, None]], [0, [], b, [a, None]]],
            "co_motion": [[0, 1]],
        }
    }
    scored = audit(packet, masks, {1: "person", 2: "person"})
    assert (scored["covered"], scored["eligible"]) == (2, 5)
    assert (scored["gap_person_switches"], scored["gap_person_links"]) == (1, 2)
    assert (scored["bridged_complete_absences"], scored["short_complete_absences"]) == (1, 1)
    assert scored["mixed_target_groups"] == 1
