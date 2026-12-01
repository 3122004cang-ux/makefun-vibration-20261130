#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads an irregularly sampled vibration series and reports its underlying
trend plus the start of any lasting or temporary change.

Input:  one UTF-8 JSON line per case, {"timestamps": [...], "values": [...]},
        from MAKEFUN_INPUT_DIR (default /input), one *.in file per case.
Output: one UTF-8 JSON line per case, {"label": ..., "onset_time": ...},
        into MAKEFUN_OUTPUT_DIR (default /output), same file stem.

Labels: sustained_rise | step_stable | spike_recovery | no_change
        | insufficient_data.  onset_time is null unless the label names
        a change.

Pure Python 3.13 standard library. Deterministic, offline, no network.
"""

import json
import os
import sys
from bisect import bisect_left

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


# --------------------------------------------------------------------------
# small numeric helpers (stdlib only)
# --------------------------------------------------------------------------

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def quantile(xs, q):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def mad(xs, med=None):
    if not xs:
        return 0.0
    if med is None:
        med = median(xs)
    return 1.4826 * median([abs(x - med) for x in xs])


# --------------------------------------------------------------------------
# inactive (floor) readings
#
# Inactive periods log a low floor value: a tight cluster of nearly
# identical tiny readings, separated from the active level by a large
# multiplicative gap.  Find the largest ratio gap between consecutive
# sorted values in the lower half; accept it as the floor boundary only
# when the lower cluster is far below the active median.
# --------------------------------------------------------------------------

def detect_floor(values):
    n = len(values)
    floor = set()
    if n < 4:
        return floor
    positives = sorted(v for v in values if v > 0)
    if len(positives) < 4:
        # everything is zero / non-positive: all floor
        return set(i for i, v in enumerate(values) if v <= 0)
    zeros = set(i for i, v in enumerate(values) if v <= 0)
    best_k = -1
    best_ratio = 1.0
    # the floor can be most of the series (a long inactive stretch),
    # so search up to all but a few readings; the guard below keeps a
    # genuine second operating level from being called floor
    limit = len(positives) - 4
    for k in range(2, limit + 1):
        lo = positives[k - 1]
        hi = positives[k]
        if lo <= 0:
            continue
        ratio = hi / lo
        if ratio > best_ratio:
            best_ratio = ratio
            best_k = k
    if best_k < 0 or best_ratio < 1.5:
        return zeros
    floor_vals = positives[:best_k]
    active_vals = positives[best_k:]
    if len(active_vals) < 5:
        return zeros
    fmed = median(floor_vals)
    amed = median(active_vals)
    if amed > 0 and fmed <= 0.30 * amed:
        floor = set(zeros)
        for i, v in enumerate(values):
            if 0 < v <= floor_vals[-1]:
                floor.add(i)
    return floor


# --------------------------------------------------------------------------
# isolated sensor glitches
#
# A glitch is a single reading far from the local median while both of
# its active neighbours agree with that median.  Steps and ramps are
# never flagged: their neighbours disagree with the local median too.
# --------------------------------------------------------------------------

def flag_glitches(ts, vs):
    n = len(ts)
    flagged = set()
    if n < 5:
        return flagged
    for i in range(n):
        lo = max(0, i - 3)
        hi = min(n, i + 4)
        window = [vs[j] for j in range(lo, hi) if j != i]
        med = median(window)
        scale = mad(window, med)
        scale = max(scale, 0.05 * abs(med), 1e-12)
        resid = abs(vs[i] - med)
        if resid <= 6.0 * scale or resid <= 0.30 * abs(med):
            continue
        # both neighbours must agree with the local median
        ok = True
        for j in (i - 1, i + 1):
            if 0 <= j < n and abs(vs[j] - med) > 3.0 * scale:
                ok = False
                break
        if ok:
            flagged.add(i)
    return flagged


# --------------------------------------------------------------------------
# rolling median smoothing
# --------------------------------------------------------------------------

def rolling_median(ts, vs, win=5):
    n = len(vs)
    half = win // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append((ts[i], median(vs[lo:hi])))
    return out


# --------------------------------------------------------------------------
# change-point scan on binned medians
#
# Active readings are grouped into bins of ~7; bin medians are robust
# to noise and glitches.  Prefix sums give O(1) pre/post means, so the
# scan over split points is linear.  A split is a candidate when the
# post window (first 14 days after the split) sits clearly above the
# pre window (30 days before it).
# --------------------------------------------------------------------------

def scan_change(ct, cv):
    n = len(ct)
    if n < 13:
        return []
    bin_size = 7
    bins = []  # (time, value)
    for i in range(0, n, bin_size):
        seg_t = ct[i:i + bin_size]
        seg_v = cv[i:i + bin_size]
        bins.append((median(seg_t), median(seg_v)))
    m = len(bins)
    if m < 4:
        return []
    pref = [0.0]
    pref2 = [0.0]
    for _, bv in bins:
        pref.append(pref[-1] + bv)
        pref2.append(pref2[-1] + bv * bv)

    def mean_sd(a, b):
        # mean and sd of bin values in bins[a:b]
        k = b - a
        if k <= 0:
            return 0.0, 0.0
        mean = (pref[b] - pref[a]) / k
        var = (pref2[b] - pref2[a]) / k - mean * mean
        return mean, (var ** 0.5 if var > 0 else 0.0)

    candidates = []
    for s in range(1, m):
        t_split = bins[s][0]
        # pre window: bins within 30 days before the split
        p0 = s - 1
        while p0 > 0 and bins[p0 - 1][0] >= t_split - 30.0:
            p0 -= 1
        # post window: bins within 14 days after the split
        p1 = s
        while p1 + 1 < m and bins[p1 + 1][0] <= t_split + 14.0:
            p1 += 1
        npre = s - p0
        npost = p1 - s + 1
        if npre >= 2 and npost >= 2:
            pre_mean, pre_sd = mean_sd(p0, s)
            post_mean, post_sd = mean_sd(s, p1 + 1)
            if post_mean > pre_mean:
                # t-statistic: tiny windows are penalised by the 1/n terms
                denom = (pre_sd * pre_sd / npre + post_sd * post_sd / npost) ** 0.5
                denom = max(denom, 1e-12)
                score = (post_mean - pre_mean) / denom
                candidates.append((score, t_split, pre_mean, post_mean,
                                   bins[p0][0], bins[p1][0]))
        # spike-oriented candidate: a brief elevation may be followed
        # by an inactive gap, so the 14-day window can hold almost
        # nothing; compare the first 7 readings after the split.
        # Try the bin's start as well as its centre: a spike that
        # starts mid-bin is mostly over by the bin's centre time, so
        # the first 7 readings from the centre are already diluted
        # by post-gap baseline readings.
        if npre >= 2:
            pre_mean, pre_sd = mean_sd(p0, s)
            spread = max(pre_sd, 1e-12)
            for t_cand in (t_split, ct[s * bin_size]):
                if t_cand > t_split:
                    continue
                j0 = bisect_left(ct, t_cand)
                after = cv[j0:j0 + 7]
                if len(after) < 4:
                    continue
                post7 = median(after)
                score = (post7 - pre_mean) / spread
                if score > 3.0:
                    candidates.append((score, t_cand, pre_mean, post7,
                                       bins[p0][0], t_cand))
    candidates.sort(key=lambda c: -c[0])
    # de-duplicate near-identical splits, keep the best few
    kept = []
    for c in candidates:
        if all(abs(c[1] - k[1]) > 3.0 for k in kept):
            kept.append(c)
        if len(kept) >= 12:
            break
    return kept


# --------------------------------------------------------------------------
# local relative slopes on the smoothed series (+/-4 days, least squares)
# --------------------------------------------------------------------------

def local_rel_slopes(ct, cv, sm=None):
    if sm is None:
        sm = rolling_median(ct, cv, 5)
    n = len(sm)
    out = []
    # sliding window: the +/-4-day window moves forward with i, so
    # its bounds only advance -- linear overall, not quadratic
    lo = 0
    hi = 0
    for i, (ti, si) in enumerate(sm):
        while lo < n and sm[lo][0] < ti - 4.0:
            lo += 1
        while hi < n and sm[hi][0] <= ti + 4.0:
            hi += 1
        a, b = lo, hi
        if b - a < 3:
            a = i - 4 if i - 4 > 0 else 0
            b = i + 5 if i + 5 < n else n
        # one pass over the window: least squares from raw sums
        # (slope = (k*S_ts - S_t*S_s) / (k*S_tt - S_t^2))
        k = b - a
        st = ss = stt = sts = 0.0
        for j in range(a, b):
            tt, sv = sm[j]
            st += tt
            ss += sv
            stt += tt * tt
            sts += tt * sv
        mt = st / k
        num = sts - k * mt * (ss / k)
        den = stt - k * mt * mt
        slope = num / den if den > 0 else 0.0
        level = abs(si) if abs(si) > 1e-12 else 1e-12
        out.append((ti, slope / level, slope))
    return out


# --------------------------------------------------------------------------
# onset by walking back along the local slope.
#
# The scan localises the change to a split, but a level crossing is
# late for a slow rise (the series only reaches the mid level well
# after the climb began) and early for a step whose pre level drifts.
# The local slope separates the two: a real departure climbs much
# faster than the baseline ever wanders, while a step is a near-vertical
# jump.  So walk back from the split while the relative slope stays
# high; the onset is where the climb starts.
# --------------------------------------------------------------------------

def slope_onset(ct, cv, split_time, level0, level1, sm=None, slopes=None):
    if sm is None:
        sm = rolling_median(ct, cv, 5)
    if len(sm) < 8:
        return None
    if slopes is None:
        slopes = local_rel_slopes(ct, cv, sm)
    rel = [r for _, r, _ in slopes]
    # first smoothed point at or after the split
    j = 0
    while j < len(sm) and sm[j][0] < split_time:
        j += 1
    if j >= len(sm):
        j = len(sm) - 1
    j_start = j
    # no slope gate here: the walk-back starts wherever the split
    # sits.  If the split is past the climb, phase 1 does nothing
    # and phase 2 stops at once (flat plateau); a step then gets its
    # onset from the mid-level crossing instead.
    # phase 1: walk back while the relative slope stays high
    while j > 0 and rel[j] >= 0.02 and sm[j][0] > split_time - 45.0:
        j -= 1
    # phase 2: keep walking back while the level stays clearly above
    # the pre level AND the climb is still going (a gentle rise
    # starts below the slope threshold, but a flat pre-change region
    # stops the walk)
    thr = level0 + 0.1 * (level1 - level0)
    while (j > 0 and sm[j][1] > thr and sm[j][0] > split_time - 45.0
           and rel[j] >= 0.005):
        j -= 1
    if j == j_start and rel[j] < 0.02 and sm[j][1] > thr:
        # the split sits on a flat plateau past the climb: this split
        # cannot localise the onset, so the caller tries the next one
        return None
    # sm[j] is the first low point going back; the climb starts after
    # it -- unless a data gap separates the two, in which case the
    # climb started somewhere in the gap and the last pre-climb
    # reading is the best anchor (the next reading is already well
    # into the climb)
    if j + 1 < len(sm) and sm[j + 1][0] - sm[j][0] > 4.0:
        return sm[j][0]
    k = j + 1 if j + 1 < len(sm) else j
    return sm[k][0]


# --------------------------------------------------------------------------
# onset refinement: first crossing of the mid level on the smoothed series
# --------------------------------------------------------------------------

def refine_onset(ct, cv, split_time, level0, level1, sm=None):
    mid = 0.5 * (level0 + level1)
    if sm is None:
        sm = rolling_median(ct, cv, 5)
    # the window reaches 15 days back so a step hidden inside an
    # inactive gap still shows its crossing (the pre-gap point is
    # inside the window and the post-gap point outside it)
    pts = [(tt, s) for tt, s in sm
           if split_time - 15.0 <= tt <= split_time + 14.0]
    for (t0, s0), (t1, s1) in zip(pts, pts[1:]):
        if s0 < mid <= s1:
            if s1 == s0:
                return t0
            frac = (mid - s0) / (s1 - s0)
            return t0 + frac * (t1 - t0)
    # fall back: midpoint between the last raw reading below mid and the
    # first raw reading at or above mid, near the split
    below = None
    above = None
    for tt, vv in zip(ct, cv):
        if tt < split_time - 10.0 or tt > split_time + 14.0:
            continue
        if vv < mid:
            below = tt
        elif above is None and below is not None:
            above = tt
            break
    if below is not None and above is not None:
        return 0.5 * (below + above)
    return split_time


# --------------------------------------------------------------------------
# shape of the post-onset series
# --------------------------------------------------------------------------

def classify_shape(ct, cv, onset, level0, sm=None):
    post = [(tt, vv) for tt, vv in zip(ct, cv) if tt >= onset]
    if len(post) < 3:
        return "step_stable"
    if sm is None:
        sm = rolling_median(ct, cv, 5)
    post_sm = [s for tt, s in sm if tt >= onset]
    peak = max(post_sm) if post_sm else level0
    k = len(post)
    q = max(1, k // 4)
    late = median([vv for _, vv in post[-q:]])
    # recovered (fully or mostly) toward the earlier baseline: a spike
    if late <= level0 + 0.4 * (peak - level0):
        return "spike_recovery"
    # step vs rise: a step is a single climb that (a) starts near the
    # pre-change level, (b) covers most of the remaining change in
    # one go, and (c) crosses the 20%-to-80% band of that change in a
    # few days or a few readings.  A rise fails at least one: its
    # steepest climb starts part-way up (a convex rise is steepest
    # at the end), or covers only a small part of the change, or
    # takes weeks to cross the band (a saturating rise that starts
    # fast).  Measuring around the climb itself, not across a data
    # gap, keeps gap-crossing steps sharp and gap-crossing rises slow.
    end_level = late
    total = end_level - level0
    if total <= 0:
        return "step_stable"
    for i in range(len(sm) - 2):
        t0, s0 = sm[i]
        if t0 < onset - 10.0 or t0 > onset + 45.0:
            continue
        jump = sm[i + 2][1] - s0
        if jump <= 0:
            continue
        local_pre = median([s for _, s in sm[max(0, i - 3):i]]) if i > 0 else s0
        local_total = end_level - local_pre
        if local_total <= 0:
            continue
        # (a) the climb starts near the pre-change level (a slow
        # pre-step drift may pre-load part of the change)
        if local_pre - level0 > 0.5 * total:
            continue
        # (b) the climb covers most of the remaining change
        if jump < 0.5 * local_total:
            continue
        # (c) the 20%-to-80% band around this climb is crossed fast
        lo_level = local_pre + 0.2 * local_total
        hi_level = local_pre + 0.8 * local_total
        t_lo = None
        t_hi = None
        for tt, s in sm:
            if tt < t0 - 3.0:
                continue
            if t_lo is None and s >= lo_level:
                t_lo = tt
            if t_lo is not None and s >= hi_level:
                t_hi = tt
                break
        if t_lo is None or t_hi is None:
            continue
        span_readings = sum(1 for tt, _ in sm if t_lo <= tt <= t_hi)
        # a rolling median smears a sharp jump over ~5 readings, so
        # the reading count allows six; a rise crosses the band over
        # many more readings than that
        if t_hi - t_lo <= 4.0 or span_readings <= 6:
            return "step_stable"
    return "sustained_rise"


# --------------------------------------------------------------------------
# rule C: a clear upward departure only at the very end, with 2-5
# elevated active readings and under 7 days of evidence, is not enough
# to call a change.
# --------------------------------------------------------------------------

def tail_is_insufficient(act_t, act_v, glitch, ct, cv):
    if len(cv) < 3:
        return True
    base_vals = cv[:-6] if len(cv) > 6 else cv[:max(1, len(cv) // 2)]
    base = median(base_vals)
    scale = mad(cv, base)
    thr = base + max(4.0 * scale, 0.10 * abs(base), 1e-12)
    # count the elevated suffix (clean readings only)
    count = 0
    j = len(cv) - 1
    while j >= 0 and cv[j] > thr and count < 6:
        count += 1
        j -= 1
    if count < 2:
        return False
    if count >= 6:
        return False
    first_tail = ct[j + 1]
    # last pre-departure active timestamp (glitches included, per rule C)
    pre_times = [tt for tt in act_t if tt < first_tail]
    if not pre_times:
        return False
    last_pre = pre_times[-1]
    midpoint = 0.5 * (last_pre + first_tail)
    return (act_t[-1] - midpoint) < 7.0


# --------------------------------------------------------------------------
# one case
# --------------------------------------------------------------------------

def classify_case(timestamps, values):
    n = len(timestamps)
    if n < 4:
        return "insufficient_data", None
    order = sorted(range(n), key=lambda i: timestamps[i])
    t = [timestamps[i] for i in order]
    v = [values[i] for i in order]

    floor = detect_floor(v)
    act_t = [t[i] for i in range(n) if i not in floor]
    act_v = [v[i] for i in range(n) if i not in floor]
    m = len(act_t)
    if m == 0:
        return "insufficient_data", None

    # Rule A: fewer than 15 active readings (glitches count as active).
    if m < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days (glitch timestamps count).
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None

    glitch = flag_glitches(act_t, act_v)
    ct = [act_t[i] for i in range(m) if i not in glitch]
    cv = [act_v[i] for i in range(m) if i not in glitch]
    if len(ct) < 13:
        # too few clean readings to judge a shape; the active set itself
        # already passed A/B, so this is a flat, judgeable series.
        return "no_change", None

    # smoothed series and local slopes, computed once and shared by
    # every split tried below (a 30000-point case must stay well
    # inside the 1.2 s limit)
    sm = rolling_median(ct, cv, 5)
    slopes = local_rel_slopes(ct, cv, sm)

    # Confirmed-change scan: try the best splits in order.  A split
    # whose slope walk-back finds nothing (the split sits past the
    # climb) is skipped for a later split; the mid-level crossing is
    # only a fallback for steps and spikes, never for a rise.
    first_passing = None
    for score, t_split, _pm, _qm, _bt0, _bt1 in scan_change(ct, cv):
        pre_raw = [vv for tt, vv in zip(ct, cv)
                   if t_split - 30.0 <= tt < t_split]
        if len(pre_raw) < 6:
            # sparse sampling: take the last 6 readings before the split
            pre_raw = [vv for tt, vv in zip(ct, cv) if tt < t_split][-6:]
        post_raw = [vv for tt, vv in zip(ct, cv)
                    if t_split <= tt < t_split + 14.0]
        if len(post_raw) < 7:
            # a spike's elevation may be followed by an inactive gap:
            # extend by count, but only within 21 days, so post-gap
            # baseline readings do not dilute the spike's level
            post_raw = [vv for tt, vv in zip(ct, cv)
                        if t_split <= tt < t_split + 21.0][:7]
        pre_all = [tt for tt in ct if tt < t_split]
        post_all = [tt for tt in ct if tt >= t_split]
        # confirmation: >=6 pre readings over >=10 days, >=7 post
        # readings over >=14 days, and enough readings in the windows
        # (the post window may hold only 3 readings when a spike is
        # followed by an inactive gap; the post-all check still holds)
        if len(pre_raw) < 6 or len(post_raw) < 3:
            continue
        if len(pre_all) < 6 or len(post_all) < 7:
            continue
        if not pre_all or not post_all:
            continue
        if pre_all[-1] - pre_all[0] < 10.0:
            continue
        if post_all[-1] - post_all[0] < 14.0:
            continue
        level0 = median(pre_raw)
        level1 = median(post_raw)
        pre_q75 = quantile(pre_raw, 0.75)
        scale = mad(pre_raw, level0)
        # guards: the new level must be genuinely new (not a recurring
        # operating level seen before), clearly above the noise, and a
        # real relative move.
        if level1 <= pre_q75:
            continue
        if level1 - level0 < max(3.5 * scale, 0.08 * abs(level0), 1e-12):
            continue
        if first_passing is None:
            first_passing = (t_split, level0, level1)
        onset = slope_onset(ct, cv, t_split, level0, level1, sm, slopes)
        if onset is None:
            continue
        onset = min(max(onset, ct[0]), ct[-1])
        shape = classify_shape(ct, cv, onset, level0, sm)
        if shape in ("step_stable", "spike_recovery"):
            # a step's / spike's onset is the sharp jump: the mid-level
            # crossing pins it, where the slope walk-back can stop
            # early in a slow pre-step drift.  If no crossing is found
            # (the jump hides inside a data gap), keep the walk-back
            # onset instead of falling back to the split itself.
            refined = refine_onset(ct, cv, t_split, level0, level1, sm)
            if abs(refined - t_split) < 1e-9:
                refined = onset
            onset = min(max(refined, ct[0]), ct[-1])
            shape = classify_shape(ct, cv, onset, level0, sm)
        if shape == "spike_recovery":
            # a spike needs a real multi-reading elevation; the span
            # is 2 days, not 3, because a sampling gap can compress
            # the visible elevation of a genuine spike
            elev = [(tt, vv) for tt, vv in zip(ct, cv)
                    if onset <= tt and vv > level0 + 0.5 * (level1 - level0)]
            if len(elev) < 4:
                continue
            if elev[-1][0] - elev[0][0] < 2.0:
                continue
        return shape, round(onset, 4)

    # No split gave a walk-back onset: fall back to the mid-level
    # crossing on the first passing split (a step or spike whose split
    # sits past its jump).
    if first_passing is not None:
        t_split, level0, level1 = first_passing
        onset = refine_onset(ct, cv, t_split, level0, level1, sm)
        onset = min(max(onset, ct[0]), ct[-1])
        shape = classify_shape(ct, cv, onset, level0, sm)
        if shape == "spike_recovery":
            elev = [(tt, vv) for tt, vv in zip(ct, cv)
                    if onset <= tt and vv > level0 + 0.5 * (level1 - level0)]
            if len(elev) >= 4 and elev[-1][0] - elev[0][0] >= 2.0:
                return shape, round(onset, 4)
        elif shape == "step_stable":
            return shape, round(onset, 4)

    # No confirmed change.  Rule C tail?
    if tail_is_insufficient(act_t, act_v, glitch, ct, cv):
        return "insufficient_data", None
    return "no_change", None


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.loads(fh.read())
    label, onset = classify_case(data["timestamps"], data["values"])
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")


def main(argv):
    if len(argv) == 3:
        process_file(argv[1], argv[2])
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(os.listdir(in_dir))
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
