"""Read scene boundaries from the ordered entries in index_total.pkl."""


def scene_bounds(index):
    """Require consecutive scans of each scene to be grouped in time order."""
    bounds = {}
    for i, (scene, timestamp) in enumerate(index):
        if scene not in bounds:
            bounds[scene] = dict(min_timestamp=timestamp, max_timestamp=timestamp,
                                 min_index=i, max_index=i)
            continue
        current = bounds[scene]
        if current["max_index"] != i - 1 or int(timestamp) <= int(current["max_timestamp"]):
            raise ValueError(f"Unordered frames in {scene}. Rebuild index_total.pkl.")
        current.update(max_timestamp=timestamp, max_index=i)
    return bounds


def pair_indices(index, start=0):
    """Return original scan IDs with a successor in the same scene."""
    if start < 0:
        raise ValueError("start_id must be non-negative.")
    return [i for i in range(start, len(index) - 1) if index[i][0] == index[i + 1][0]]
