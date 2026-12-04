"""Shared event-window rules used by feature extraction"""

def intervals(mask):
    """Mask -> start/end row pairs; end row excluded"""
    mask = mask.fillna(False).reset_index(drop=True)
    starts = mask.index[mask & ~mask.shift(fill_value=False)]
    ends = mask.index[mask & ~mask.shift(-1, fill_value=False)] + 1
    return list(zip(starts, ends))

def roundabout(telem):
    # ROUNDABOUT: 35 sign, then -3 sign; include approach + full 10mph section
    if not {"Signs", "Speed Limit"}.issubset(telem.columns): return None, "missing_headers"
    candidates = []
    for start, end in intervals(telem["Speed Limit"].eq(10)):
        if end == len(telem): continue
        approach_telem = telem.iloc[:start + 1]
        signs = approach_telem.index[approach_telem["Signs"].eq(-3)]
        if len(signs) == 0: continue
        marker = signs[-1]
        if "Sim Time" in telem and telem.loc[start, "Sim Time"] - telem.loc[marker, "Sim Time"] > 2: continue
        sign35 = [a for a, b in intervals(approach_telem["Signs"].eq(35)) if b <= marker]
        if sign35: candidates.append((sign35[-1], end))
    if len(candidates) != 1: return None, "weird_bounds"
    return candidates[0], "candidate"

def collision_avoidance(telem):
    # 1st car pulling out; includes the marker's "extra time" recovery period
    if "Events" not in telem: return None, "missing_headers"
    candidates = intervals(telem["Events"].eq(1))
    if len(candidates) != 1: return None, "weird_bounds"
    start, end = candidates[0]
    if start == 0 or end == len(telem): return None, "truncated_marker"
    # event codes change meaning across scenarios; scenario 3 uses code 1
    # for lane closure, independently identified by its -6/-7 sign brackets
    if "Signs" in telem:
        before = telem["Signs"].iloc[:start].dropna()
        after = telem["Signs"].iloc[end:].dropna()
        before = before.loc[before.ne(0)]
        after = after.loc[after.ne(0)]
        if len(before) and len(after) and before.iloc[-1] == -6 and after.iloc[0] == -7: return None, "event1_is_lane_closure"
    return (start, end), "candidate"
