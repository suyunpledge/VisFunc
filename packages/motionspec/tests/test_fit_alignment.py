"""The batched curve search must preserve scalar order, costs and time shifts."""

import numpy as np
import pytest
from motionspec import fit


def scalar(t, p, start, end):
    pad = max(1, int(np.ceil((end - start) / 2)))
    lo, hi = max(0, start - pad), min(len(t) - 1, end + pad)
    w = slice(lo, hi + 1)
    rows = []
    for name, params in fit.NAMED.items():
        choices = []
        for s in range(lo, start + 1):
            for e in range(end, hi + 1):
                if t[e] <= t[s]:
                    continue
                tau = (t[w] - t[s]) / (t[e] - t[s])
                error = fit._rmse(fit.bezier_ease(*params, tau), p[w])
                choices.append((error + 0.0002 * (start - s + e - end), error, s, e))
        _, error, s, e = min(choices, key=lambda row: row[0])
        rows.append(
            dict(
                name=name,
                rmse=round(error, 4),
                duration_ms=round(float(t[e] - t[s]), 1),
                start_shift_ms=round(float(t[s] - t[start]), 1),
            )
        )
    return sorted(rows, key=lambda row: row["rmse"])


@pytest.mark.parametrize("interval", [(0, 19), (0, 15), (4, 19), (6, 14)])
@pytest.mark.parametrize("cells", [40, 65536])
def test_curve_grid_matches_scalar_including_chunk_boundaries(monkeypatch, interval, cells):
    rng = np.random.default_rng(85)
    stamps = np.cumsum(rng.uniform(12, 28, size=20))
    p = np.clip((stamps - stamps[3]) / (stamps[17] - stamps[3]), 0, 1)
    p[8:13] += rng.uniform(-0.1, 0.1, size=5)
    wanted = scalar(stamps, p, *interval)
    monkeypatch.setattr(fit, "_ALIGNMENT_CELLS", cells)
    assert fit.rank_named(stamps, p, *interval) == wanted


def test_curve_search_rejects_zero_span():
    with pytest.raises(ValueError, match="positive time span"):
        fit.rank_named(np.zeros(10), np.zeros(10), 2, 7)
