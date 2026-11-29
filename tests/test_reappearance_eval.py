import numpy as np

from bench import pure_parts_eval as base
from bench.reappearance_eval import audit, matches_frozen_digest


def test_windows_frozen_manifest_authenticates_both_git_newlines_but_rejects_changed_values():
    windows = b'{\r\n "case": 103\r\n}\r\n'
    digest = base.sha(windows)
    for raw in (windows, windows.replace(b"\r\n", b"\n")):
        assert matches_frozen_digest(raw, digest)
        assert not matches_frozen_digest(raw.replace(b"103", b"104"), digest)


def test_historical_return_and_persistent_bridge_have_distinct_denominators():
    frames = list(range(6))
    masks = []
    for t in frames:
        mask = np.zeros((8, 8), np.uint16)
        mask[2, 2] = 2000
        if t != 2:
            mask[5, 5] = 2001
        masks.append(mask)
    hidden, actor = [625, 625], [250, 250]

    def measure(paths):
        parts = {
            "samples": [[i, i * 200] for i in frames],
            "analysis_size": [8, 8],
            "xy_scale": 1000,
            "parts": [[None, [], row[-1], row[:-1]] for row in paths],
        }
        return audit(parts, masks, frames, [[2000, 2001, 1, 3]])[0]

    stats = measure(
        [[hidden, hidden, None, None, None, None], [None, None, None, hidden, None, None]]
    )
    assert stats["first"] == stats["historical_first"] == 1
    assert stats["local"] == stats["strict"] == 0
    stats = measure([[hidden, hidden, None, hidden, hidden, None]])
    assert (stats["local"], stats["strict"]) == (1, 0)
    stats = measure([[hidden, hidden, None, hidden, actor, hidden]])
    assert stats["local"] == 1 and stats["strict"] == 0
    assert stats["adjacent_switches"] == 2 and stats["adjacent_person_links"] == 3
    stats = measure([[hidden, hidden, None, hidden, hidden, hidden]])
    assert stats["local"] == stats["strict"] == stats["two_sided"] == 1
