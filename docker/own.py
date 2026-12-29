"""Independent implementation written from the paper's equations (3)-(5) and Algorithm 1.

The paper gives no rule for change points that are too close; here the strongest peak wins
(score = s_pos/theta_pos + s_feat/theta_feat) and any other within min_seg steps is dropped.
"""
import numpy as np


def median_filter(gaze, half):
    """gaze (N, 4) -> running median over t-half .. t+half (cut at the ends)."""
    n = len(gaze)
    return np.stack([np.median(gaze[max(0, t - half): min(n, t + half + 1)], axis=0) for t in range(n)])


def pos_score(filtered):
    s = np.zeros(len(filtered))
    s[1:] = np.sqrt(((filtered[1:] - filtered[:-1]) ** 2).sum(axis=1))
    return s


def feat_score(feat):
    """feat (N, 2, D), unit vectors."""
    s = np.zeros(len(feat))
    cos = (feat[1:] * feat[:-1]).sum(axis=2)
    s[1:] = np.log(2) - np.log(cos + 1).mean(axis=1)
    return s


def detect(sp, sf, tp, tf, min_seg):
    """tf=None: position only; tp=None: feature only."""
    n = len(sp)
    ok = np.ones(n, bool)
    total = np.zeros(n)
    if tp is not None:
        ok &= sp > tp
        total += sp / tp
    if tf is not None:
        ok &= sf > tf
        total += sf / tf
    kept = []
    for t in sorted(np.flatnonzero(ok), key=lambda i: -total[i]):
        if t >= min_seg and n - t >= min_seg and all(abs(t - k) >= min_seg for k in kept):
            kept.append(int(t))
    return sorted(kept)


def decompose(scores, tp, tf, min_seg, max_iter=500):
    """scores: list of (s_pos, s_feat) per demonstration. Returns initial cuts, refined cuts, sub-task count."""
    first = [detect(sp, sf, tp, tf, min_seg) for sp, sf in scores]
    values, counts = np.unique([len(c) for c in first], return_counts=True)
    goal = values[np.argmax(counts)]
    final = []
    for (sp, sf), cuts in zip(scores, first):
        k = 1.0
        for _ in range(max_iter):
            if len(cuts) == goal:
                break
            k *= 0.99 if len(cuts) < goal else 1.01
            cuts = detect(sp, sf, tp and tp * k, tf and tf * k, min_seg)
        final.append(cuts)
    return first, final, int(goal) + 1
