"""Offline demo: the notebook's detection and refinement on stored position / CLIP scores of the three
public WrapCandy demonstrations (docker/signals.npz, no images), the own implementation, synthetic gaze.
When /data holds example_demo*.h5, the whole notebook (with CLIP) runs first on those files."""
import glob
import os
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analyse
import own

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    out = os.environ.get("OUT", "/out")
    if not os.access(out, os.W_OK):
        out = tempfile.mkdtemp()
    path = os.path.join(HERE, "signals.npz")
    if glob.glob("/data/*.h5"):
        subprocess.run([sys.executable, os.path.join(HERE, "run_notebook.py"), "--out", out], check=True)
        path = sorted(glob.glob(os.path.join(out, "raw_*.npz")), key=os.path.getmtime)[-1]
    print("[demo] signals:", path)
    change, detect = analyse.authors()
    z, n, sig = analyse.load(path)
    scores = []
    for i in range(n):
        if f"gaze{i}" in z:  # only with the recordings: raw gaze is not redistributed
            w, h = z[f"shape{i}"][2], z[f"shape{i}"][1]
            gaze = np.clip(np.round(z[f"gaze{i}"]).reshape(-1, 4), 0, [w, h, w, h])
            med = np.trunc(own.median_filter(gaze, 20)).astype(int)
            unit = np.ones((len(med), 2, 1))
            sp, _ = change(med.reshape(-1, 2, 2), unit)
        else:
            sp = z[f"spos{i}"]
        scores.append((np.array(sp), sig[20][i][1]))
    first, final = analyse.refine_like_notebook(detect, scores, 50, .04, 30)
    _, mine, k = own.decompose(scores, 50, .04, 30)
    ok = k == 4
    print("[demo] demo | steps | first count | cuts (authors' code) | own code | sub-tasks (paper: 4)")
    for i in range(n):
        good = len(final[i]) - 1 == 4 and all(abs(a - b) <= 2 for a, b in zip(final[i][1:-1], mine[i]))
        ok &= good and len(mine[i]) == 3
        print(f"[demo] {i + 1} | {final[i][-1]} | {len(first[i]) - 1} | {final[i][1:-1]} | {mine[i]} | {len(final[i]) - 1}")
    syn = analyse.synthetic_table(detect, 60)
    ok &= syn[1][1] >= .95
    fig, ax = plt.subplots(n, 1, figsize=(9, 2.4 * n), squeeze=False)
    for i, a in enumerate(ax[:, 0]):
        t = np.arange(len(scores[i][0])) / 10
        a.plot(t, scores[i][0] / 50, label="position score / 50", color="#c2571a")
        a.plot(t, scores[i][1] / .04, label="feature score / 0.04", color="#2a6fbb", lw=1)
        a.axhline(1, color="k", lw=.8)
        for c in final[i][1:-1]:
            a.axvline(c / 10, color="0.4", ls="--", lw=1)
        a.set(ylabel=f"demo {i + 1}", ylim=(0, 6))
    ax[0, 0].legend(loc="upper right", fontsize=8)
    ax[-1, 0].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "demo.png"), dpi=110)
    print("[demo] figure:", os.path.join(out, "demo.png"))
    print("[demo] RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
