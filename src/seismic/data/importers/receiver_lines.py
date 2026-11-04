"""Source-order receiver segments, retained from the first-break geometry rule.

The importer owns organization only. Split by the retained shot header to keep
all segments of a shot together; no patch or split allocation occurs here.
"""

import numpy as np


def receiver_line_groups(headers, params):
    """Yield original trace indices without merging noncontiguous shot blocks."""
    shot, line, x, y = (
        headers[params[key]["name"]]
        for key in ("shot_header", "line_header", "x_header", "y_header")
    )
    # Cast before differencing: raw integer headers can overflow int32.
    x, y = x.astype(np.float64), y.astype(np.float64)
    ends = np.r_[0, np.flatnonzero(shot[1:] != shot[:-1]) + 1, len(shot)]
    for start, stop in zip(ends[:-1], ends[1:]):
        if start == stop:
            continue
        values = line[start:stop]
        if np.any(values != 0):
            jumps = np.flatnonzero(values[1:] != values[:-1]) + 1
        else:
            distances = np.hypot(np.diff(x[start:stop]), np.diff(y[start:stop]))
            finite = np.isfinite(distances)
            nonzero = distances[finite & (distances > 0)]
            threshold = (
                max(
                    params["distance_floor"],
                    params["median_multiplier"] * float(np.median(nonzero)),
                )
                if nonzero.size
                else float("inf")
            )
            jumps = np.flatnonzero(finite & (distances > threshold)) + 1
        boundaries = np.r_[start, start + jumps, stop]
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            yield np.arange(a, b, dtype=np.int64)
