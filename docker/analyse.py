"""Checks on the saved signals: ablations, parameter sweeps, own implementation, synthetic gaze.

Input: raw_*.npz of run_notebook.py, or docker/signals.npz (change scores and cuts only).
"""
import csv
import os

import numpy as np

import nb
import own

PAPER_REFINED = np.array([  # Fig. 4 (a), bottom: WrapCandy with refinement, rows w=5..30, columns theta=25..150
    [0.0, .84, .84, .84, .84, .84], [.95] * 6, [.97] * 6, [1.0] * 6, [.92] * 6, [.61, .61, .61, .61, 0, 0]])
WINDOWS = [5, 10, 15, 20, 25, 30]
THETAS = [25, 50, 75, 100, 125, 150]


def authors():
    g = nb.run([0, 11, 14])
    return g["change_score"], g["detect_transition"]


def refine_like_notebook(detect, scores, t1, t2, min_seg, refine=True):
    """The notebook's cells 16, 18 and 20 for any thresholds. A threshold of None switches the score off."""
    def run(sp, sf, k):
        a, b = (sp, t1 * k) if t1 is not None else (np.ones(len(sp)), 0.0)
        c, d = (sf, t2 * k) if t2 is not None else (np.ones(len(sf)), 0.0)
        return [int(v) for v in detect(a, c, b, d, min_seg)]

    first = [run(sp, sf, 1.0) for sp, sf in scores]
    v, c = np.unique([len(s) for s in first], return_counts=True)
    goal = v[np.argmax(c)]
    final = []
    for (sp, sf), s in zip(scores, first):
        k = 1.0
        for _ in range(500 if refine else 0):
            if len(s) == goal:
                break
            k += 0.01 if len(s) > goal else -0.01
            s = run(sp, sf, k)
        final.append(s)
    return first, final


def same(ref, seg, tol):
    return len(ref) == len(seg) and all(abs(a - b) <= tol for a, b in zip(ref[1:-1], seg[1:-1]))


def load(path):
    z = np.load(path)
    n = 0
    while f"spos{n}" in z:
        n += 1
    sig = {}
    for w in WINDOWS:
        pre = "" if w == 20 else f"w{w}_"
        if f"{pre}sfeat0" in z:
            sig[w] = [(z[f"{pre}spos{i}"], z[f"{pre}sfeat{i}"]) for i in range(n)]
    return z, n, sig


def synthetic(detect, kind, rng, n_sig=200, gap=40, noise=5.0, outliers=0.02, blink=0, drift=0.0, half=20):
    """Position-only detection on step signals with known transitions; returns recall, delays, false-cut share."""
    hit, total, false, delays = 0, 0, 0, []
    for _ in range(n_sig):
        dwell = rng.integers(gap, gap + 40, 5) if kind != "short" else np.array([60, gap, 60, gap, 60])
        true = np.cumsum(dwell)[:-1]
        pts = [np.array([rng.uniform(200, 1080), rng.uniform(150, 570)])]
        while len(pts) < 5:
            q = np.array([rng.uniform(200, 1080), rng.uniform(150, 570)])
            if np.linalg.norm(q - pts[-1]) >= 150:
                pts.append(q)
        g = np.concatenate([p + np.outer(np.arange(m), rng.normal(size=2) * drift / 1.4) for p, m in zip(pts, dwell)])
        g = np.hstack([g, g - [15, 0]]) + rng.normal(0, noise, (len(g), 4))
        bad = rng.random(len(g)) < outliers
        g[bad] = rng.uniform(0, 720, (bad.sum(), 4))
        for _ in range(3 if blink else 0):
            s = rng.integers(0, len(g) - blink)
            g[s:s + blink] = 0
        sp = own.pos_score(np.trunc(own.median_filter(np.round(g), half)))
        cuts = np.array(detect(sp, np.ones(len(sp)), 50, 0, 30)[1:-1])
        d = [cuts[np.argmin(abs(cuts - t))] - t if len(cuts) else 999 for t in true]
        ok = [abs(v) <= 3 for v in d]
        hit += sum(ok)
        total += len(true)
        delays += [int(v) for v, o in zip(d, ok) if o]
        false += any(min(abs(true - c)) > 3 for c in cuts)
    return hit / total, float(np.mean(np.abs(delays))) if delays else float("nan"), false / n_sig


def synthetic_table(detect, n_sig=200):
    cases = [("clean steps, gap 40-79", dict(noise=0, outliers=0)),
             ("C6: noise 5 px, 2 % outliers", {}),
             ("noise 15 px, 5 % outliers", dict(noise=15, outliers=.05)),
             ("+ 3 blinks of 5 samples", dict(blink=5)),
             ("+ 3 blinks of 15 samples", dict(blink=15)),
             ("+ drift 2 px/step", dict(drift=2)),
             ("short dwells of 30", dict(kind="short", gap=30)),
             ("short dwells of 25", dict(kind="short", gap=25)),
             ("short dwells of 20", dict(kind="short", gap=20)),
             ("short dwells of 15", dict(kind="short", gap=15)),
             ("short dwells of 20, half window 10", dict(kind="short", gap=20, half=10))]
    out = []
    for name, kw in cases:
        kw = dict(kw)
        kind = kw.pop("kind", "long")
        out.append((name,) + synthetic(detect, kind, np.random.default_rng(1), n_sig=n_sig, **kw))
        print("[synthetic] %-38s recall %.3f  mean |delay| %.2f steps  signals with a false cut %.3f" % out[-1])
    return out


def grid(detect, sig, n, ref, t2, min_seg_of, refine=True):
    share = np.full((len(WINDOWS), len(THETAS)), np.nan)
    rows = []
    for a, w in enumerate(WINDOWS):
        if w not in sig:
            continue
        for b, t in enumerate(THETAS):
            _, fin = refine_like_notebook(detect, sig[w], t, t2, min_seg_of(w), refine)
            good = [same(ref[i], fin[i], 10) for i in range(n)]
            share[a, b] = np.mean(good)
            rows.append(dict(window=w, theta_pos=t, theta_feat=t2, min_seg=min_seg_of(w), refine=refine,
                             n_same_count=sum(len(ref[i]) == len(fin[i]) for i in range(n)), n_good=sum(good),
                             cuts=" | ".join(str(f[1:-1]) for f in fin)))
    return share, rows


def main():
    path = os.environ.get("RAW", "/out/raw_cuda.npz")
    out = os.environ.get("OUT", "/out")
    change, detect = authors()
    z, n, sig = load(path)
    ref = [z[f"final{i}"].tolist() for i in range(n)]
    for i in range(n):
        med = own.median_filter(np.clip(np.round(z[f"gaze{i}"]).reshape(-1, 4), 0, np.tile(z[f"shape{i}"][[2, 1]], 2)), 20)
        assert np.array_equal(np.trunc(med), z[f"median{i}"].reshape(-1, 4)), "median filter differs"
    print("frame shapes", [z[f"shape{i}"].tolist() for i in range(n)], "median filter equal to the notebook's")
    base = sig[20]
    print("== ablations (notebook parameters: w 20, 50, 0.04, min 30)")
    for name, t1, t2, r in [("ours", 50, .04, True), ("w/o refine", 50, .04, False), ("w/o feat", 50, None, True),
                            ("w/o feat, refine", 50, None, False), ("w/o pos", None, .04, True),
                            ("w/o pos, refine", None, .04, False), ("paper text theta_feat 0.03", 50, .03, True),
                            ("paper caption theta_feat 0.05", 50, .05, True)]:
        fst, fin = refine_like_notebook(detect, base, t1, t2, 30, r)
        print(f"{name:32s}", [f[1:-1] for f in fin], "first:", [len(f) - 1 for f in fst],
              "minority:", sum(not same(ref[i], fin[i], 10) for i in range(n)))
    if 10 in sig:
        for t2 in (.03, .04, .05):
            for ms in (15, 30):
                _, fin = refine_like_notebook(detect, sig[10], 50, t2, ms)
                print(f"half window 10 (paper eq. 3), theta_feat {t2}, min_seg {ms}:", [f[1:-1] for f in fin])
    print("== sweep, position only (setting of Fig. 4)")
    rows = []
    for refine in (False, True):
        s, r = grid(detect, sig, n, ref, None, lambda w: round(1.5 * w), refine)
        rows += r
        print("refine" if refine else "no refine", "share of demos right (rows w, columns theta)\n", np.round(s, 2))
    hi, lo = PAPER_REFINED >= .9, PAPER_REFINED <= .1
    print("agreement with Fig. 4a: cells >=0.9 all right %d/%d; cells <=0.1 not all right %d/%d"
          % ((s[hi] == 1).sum(), hi.sum(), (s[lo] < 1).sum(), lo.sum()))
    core = s[1:5, 0:3]
    print("C5 position only: %d/%d settings right in all demos" % ((core == 1).sum(), core.size))
    print("== sweep with features")
    allrows = []
    for t2 in (.03, .04, .05):
        s, r = grid(detect, sig, n, ref, t2, lambda w: round(1.5 * w))
        allrows += r
        print("theta_feat", t2, "\n", np.round(s, 2), "C5: %d/12" % (s[1:5, :3] == 1).sum())
    for ms in (5, 10, 20, 30, 40, 50, 60):
        s, r = grid(detect, sig, n, ref, .04, lambda w, m=ms: m)
        allrows += r
        print("min_seg", ms, "settings with all right: %d/36, C5 region %d/12" % ((s == 1).sum(), (s[1:5, :3] == 1).sum()))
    rows += allrows
    print("all feature settings: same count in all demos %.3f, cuts within 1 s in all demos %.3f (n=%d)"
          % (np.mean([r["n_same_count"] == n for r in allrows]), np.mean([r["n_good"] == n for r in allrows]), len(allrows)))
    with open(os.path.join(out, "sweep.csv"), "w", newline="", encoding="utf-8") as f:
        c = csv.DictWriter(f, rows[0].keys())
        c.writeheader()
        c.writerows(rows)
    if "own_feat0" in z:
        print("== own implementation, own crops and features (float32)")
        sc = [(own.pos_score(z[f"own_median{i}"]), own.feat_score(z[f"own_feat{i}"])) for i in range(n)]
        first, fin, k = own.decompose(sc, 50, .04, 30)
        print("sub-tasks", k, "first", first, "final", fin)
        print("differences to the notebook (steps)", [[a - b for a, b in zip(fin[i], ref[i][1:-1])] for i in range(n)])
        np.savez_compressed(os.path.join(out, "own_scores.npz"),
                            **{f"{k}{i}": v for i in range(n) for k, v in zip(("spos", "sfeat"), sc[i])})
    print("== scores at the cuts, and largest scores elsewhere (> 10 steps away)")
    for i in range(n):
        sp, sf = base[i]
        far = np.array([min(abs(t - c) for c in ref[i][1:-1]) > 10 for t in range(len(sp))])
        print(i, [(c, round(float(sp[c]), 1), round(float(sf[c]), 3)) for c in ref[i][1:-1]],
              "elsewhere", round(float(sp[far].max()), 1), round(float(sf[far].max()), 3))
    synthetic_table(detect)


if __name__ == "__main__":
    main()
