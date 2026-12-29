"""Run the authors' notebook on example_demo*.h5 (read only) and save all signals.

Skipped cells: 2 (pip + download), 22 (writes into the .h5 files), 24 (shows what 22 wrote).
"""
import argparse
import glob
import os
import tempfile
import time

import h5py
import numpy as np
import torch
from PIL import Image

import nb
import own

SHIM = """
_shown = []
def display(img):
    _shown.append(img)
"""
RECORD = """
_rec = []
_extract = extract_gaze_info
def extract_gaze_info(*a, **k):
    r = _extract(*a, **k)
    _rec.append(r)
    return r
"""


def own_features(path, half, model, device):
    """Own crop (256 px of 1280 centred on the filtered gaze, black outside) and own CLIP preprocessing, float32."""
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
    with h5py.File(path, "r") as f:
        gaze = np.asarray(f["gaze"], float).reshape(-1, 4)
        h, w = f["left_img"].shape[1:3]
        gaze = np.clip(gaze, 0, [w, h, w, h])
        g = own.median_filter(gaze, half)
        half_box = 128 * w / 1280
        feats = []
        for start in range(0, len(g), 32):
            batch = []
            for t in range(start, min(start + 32, len(g))):
                for lr, key in enumerate(("left_img", "right_img")):
                    x, y = g[t, 2 * lr: 2 * lr + 2]
                    im = Image.fromarray(f[key][t][:, :, ::-1])
                    box = [int(round(v)) for v in (x - half_box, y - half_box, x + half_box, y + half_box)]
                    im = im.crop(box).resize((224, 224), Image.BICUBIC)
                    v = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
                    batch.append((v - mean) / std)
            with torch.no_grad():
                z = model.encode_image(torch.stack(batch).to(device)).float()
                z = (z / z.norm(dim=1, keepdim=True)).cpu().numpy()
            feats.append(z.reshape(-1, 2, z.shape[1]))
    return g, np.concatenate(feats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/data")
    p.add_argument("--out", default="/out")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--windows", default="", help="extra window sizes, e.g. 5,10,15,25,30")
    p.add_argument("--own", action="store_true", help="also compute the features with the own code")
    a = p.parse_args()
    tag = a.device.split(":")[0]
    files = sorted(glob.glob(os.path.join(a.data, "*.h5")))
    with tempfile.TemporaryDirectory() as d:
        os.mkdir(os.path.join(d, "dataset"))
        for f in files:
            os.symlink(os.path.abspath(f), os.path.join(d, "dataset", os.path.basename(f)))
        os.chdir(d)
        t0 = time.time()
        g = nb.run([SHIM, 0, 3, 5, "device = torch.device(DEVICE_NAME)", 6, 8, 10, RECORD, 11, 12, 14, 15, 16,
                    "_initial = [list(s) for s in data_seg_steps]", 18, 20], {"DEVICE_NAME": a.device})
        print(f"[notebook] device={a.device} {time.time() - t0:.0f} s")
        save = {}
        for i, f in enumerate(files):
            with h5py.File(f, "r") as h:
                save[f"gaze{i}"] = np.asarray(h["gaze"])
                save[f"shape{i}"] = np.array(h["left_img"].shape)
            save[f"median{i}"], save[f"feat{i}"] = g["_rec"][i]
            save[f"spos{i}"] = np.array(g["data_score_gazes"][i])
            save[f"sfeat{i}"] = np.array(g["data_score_features"][i])
            save[f"initial{i}"] = np.array(g["_initial"][i])
            save[f"final{i}"] = np.array(g["data_seg_steps"][i])
            print(f"[notebook] {os.path.basename(f)} initial={g['_initial'][i]} final={g['data_seg_steps'][i]}")
        print("[notebook] failures:", g["failure_count"], "sub-tasks:", g["seg_num"])
        for w in [int(v) for v in a.windows.split(",") if v]:
            for i, f in enumerate(files):
                med, feat = g["_extract"](f, w, 256, 128, g["device"], g["model"], g["preprocess"])
                sp, sf = g["change_score"](med, feat)
                save[f"w{w}_median{i}"], save[f"w{w}_spos{i}"], save[f"w{w}_sfeat{i}"] = med, np.array(sp), np.array(sf)
            print("[windows] done", w, flush=True)
        if a.own:
            for i, f in enumerate(files):
                save[f"own_median{i}"], save[f"own_feat{i}"] = own_features(f, 20, g["model"], a.device)
            print("[own] features done")
        np.savez_compressed(os.path.join(a.out, f"raw_{tag}.npz"), **save)


if __name__ == "__main__":
    main()
