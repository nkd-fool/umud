"""Stage79: bounded inner-border proxy on original78 FL-good chords only."""
import math
import numpy as np

ROOT_TOL = 1e-10
BORDER_TOL = 1e-9


def weighted_median(values, weights):
    values, weights = np.asarray(values, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def fl_summary(lengths, weights):
    lengths, weights = np.asarray(lengths, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    assert lengths.shape == weights.shape
    good = np.isfinite(lengths) & (lengths > 10) & (lengths < 300)
    fallback = not bool(good.any())
    raw = 70.0 if fallback else weighted_median(lengths[good], weights[good])
    pre_clip = raw * 0.9
    clipped = float(np.clip(pre_clip, 30, 200))
    # Source78 pandas float column rounding uses NumPy round, not Python round.
    return dict(raw=raw, pre_clip=pre_clip, post_clip=clipped,
                final=float(np.round(clipped, 3)), fallback=fallback,
                clipped=clipped != pre_clip, good=good.tolist())


def roots_in_chord(poly):
    if not np.any(poly):
        return [], 'coincident_border'
    roots = np.roots(poly)
    accepted = [float(np.clip(r.real, 0, 1)) for r in roots
                if abs(r.imag) <= ROOT_TOL and -ROOT_TOL <= r.real <= 1 + ROOT_TOL]
    return accepted, None


def interval_minimum(poly, lo, hi):
    points = [lo, hi]
    if len(poly) == 3 and poly[0] != 0:
        vertex = -poly[1] / (2 * poly[0])
        if lo < vertex < hi:
            points.append(float(vertex))
    values = [float(np.polyval(poly, t)) for t in points]
    return dict(t=points, values=values, minimum=min(values))


def inner_chord(sup, deep, shallow_point, deep_point):
    """No alternative interval/root search, refit, probability read or fallback."""
    start, end = np.asarray(shallow_point, dtype=np.float64), np.asarray(deep_point, dtype=np.float64)
    assert start.shape == end.shape == (2,) and np.isfinite([start, end]).all()
    assert all(len(curve) == 4 and 2 <= len(curve[0]) <= 3 for curve in (sup, deep))
    assert all(np.isfinite(curve[0]).all() and math.isfinite(curve[3]) and curve[3] >= 0 for curve in (sup, deep))
    delta = end - start
    original = float(np.linalg.norm(delta))
    assert math.isfinite(original) and original > 0
    x = np.poly1d([delta[0], start[0]])
    y = np.poly1d([delta[1], start[1]])
    shallow = (y - np.poly1d(sup[0])(x) - sup[3] / 2).c
    bottom = (np.poly1d(deep[0])(x) - deep[3] / 2 - y).c
    scale = max(1., float(np.abs(shallow).sum()), float(np.abs(bottom).sum()),
                float(np.abs(start).max()), float(np.abs(end).max()))
    tolerance = BORDER_TOL * scale
    result = dict(original_length=original, shallow_difference=shallow.tolist(),
                  deep_difference=bottom.tolist(), border_tolerance=tolerance)
    rs, why_s = roots_in_chord(shallow)
    rd, why_d = roots_in_chord(bottom)
    result.update(shallow_roots=rs, deep_roots=rd)
    if why_s or why_d or not rs or not rd:
        return dict(result, accepted=False, reason=why_s or why_d or ('missing_shallow_root' if not rs else 'missing_deep_root'))
    ts, td = min(rs, key=abs), min(rd, key=lambda value: abs(value - 1))
    result.update(t_shallow=ts, t_deep=td)
    residuals = [float(np.polyval(shallow, ts)), float(np.polyval(bottom, td))]
    result['root_residuals'] = residuals
    if any(abs(value) > tolerance for value in residuals):
        return dict(result, accepted=False, reason='root_residual')
    if not ts < td:
        return dict(result, accepted=False, reason='reversed_or_empty_interval')
    cs, cd = interval_minimum(shallow, ts, td), interval_minimum(bottom, ts, td)
    result.update(shallow_interval=cs, deep_interval=cd)
    if cs['minimum'] < -tolerance or cd['minimum'] < -tolerance:
        return dict(result, accepted=False, reason='interval_outside_inner_borders')
    length = original * (td - ts)
    assert math.isfinite(length) and 0 < length <= original
    result.update(length=length, inner_shallow=(start + ts * delta).tolist(),
                  inner_deep=(start + td * delta).tolist())
    if not 10 < length < 300:
        return dict(result, accepted=False, reason='strict_FL_length_range')
    return dict(result, accepted=True, reason='accepted')


def replay_geometry(trace, expected_raw, guard=lambda: None):
    returned = [e['values'] for e in trace['source_events']
                if e['function'] == 'measure' and e['event'] == 'return']
    assert len(returned) == 1
    saved = returned[0]
    events = [e['values'] for e in trace['source_events']
              if e['function'] == 'measure' and e['event'] == 'append_fls']
    lengths = np.asarray(saved['fls'], dtype=np.float64)
    weights = np.asarray(saved['ws'], dtype=np.float64)
    assert len(events) == len(lengths) == len(weights)
    assert np.isfinite(weights).all() and (weights > 0).all()
    baseline = fl_summary(lengths, weights)
    assert baseline['good'] == saved['good']
    assert baseline['raw'] == expected_raw
    for i, event in enumerate(events):
        guard()
        assert event['sup'] == saved['sup'] and event['deep'] == saved['deep']
        assert event['L'] == weights[i]
        one, two = event.get('p1'), event.get('p2')
        value = float(np.linalg.norm(np.asarray(one) - np.asarray(two))) if one is not None and two is not None else np.nan
        assert (math.isnan(value) and math.isnan(lengths[i])) or value == lengths[i]
        assert event['fls'][-1] == (float(lengths[i]) if math.isfinite(lengths[i]) else None)
    return saved, events, baseline


def change_image(trace, expected_raw, guard=lambda: None):
    saved, events, baseline = replay_geometry(trace, expected_raw, guard)
    candidates, weights, diagnostics = [], [], []
    old_good = baseline['good']
    for index, event in enumerate(events):
        guard()
        if not old_good[index]:
            diagnostics.append(dict(component=index, original_good=False, accepted=False, reason='original_not_FL_good'))
            continue
        record = inner_chord(saved['sup'], saved['deep'], event['p1'], event['p2'])
        one, two = event['p1'], event['p2']
        record.update(component=index, original_good=True, weight=event['L'],
            original_outside_curve_support=not (saved['sup'][1] <= one[0] <= saved['sup'][2] and saved['deep'][1] <= two[0] <= saved['deep'][2]))
        if record['accepted']:
            candidates.append(record['length']); weights.append(event['L'])
            record['inner_outside_curve_support'] = not (saved['sup'][1] <= record['inner_shallow'][0] <= saved['sup'][2] and saved['deep'][1] <= record['inner_deep'][0] <= saved['deep'][2])
        diagnostics.append(record)
    changed = fl_summary(candidates, weights)
    return dict(image_id=trace['image_id'], baseline=baseline, candidate=changed,
                new_fallback=changed['fallback'] and not baseline['fallback'],
                new_clip=changed['clipped'] and not baseline['clipped'],
                raw_median_changed=changed['raw'] != baseline['raw'],
                raw_median_increased=changed['raw'] > baseline['raw'],
                final_delta=changed['final'] - baseline['final'], components=diagnostics)
