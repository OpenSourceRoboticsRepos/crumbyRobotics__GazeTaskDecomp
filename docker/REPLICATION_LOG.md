---
venue: IROS
year: 2025
repo: crumbyRobotics__GazeTaskDecomp
url: https://github.com/crumbyRobotics/GazeTaskDecomp
commit: a3c2a7e
paper: Gaze-Guided Task Decomposition for Imitation Learning in Robotic Manipulation
languages: Python (Jupyter notebook)
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, Dockerfile.dockerignore, docker/
base_image: python:3.10-slim-bookworm
gpu_required: optional
data: "downloaded 7.07 GB (three WrapCandy demonstrations, Google Drive, not redistributed); only the change scores computed here are in docker/signals.npz"
demo: "authors' detection and refinement on the stored position and CLIP scores of the 3 public demos, own implementation, synthetic gaze"
run_command: docker build -t gazetaskdecomp:demo . && docker run --rm --init --network none gazetaskdecomp:demo
result: partial
result_detail: "3 of 3 public demos split into the paper's 4 sub-tasks, cuts identical to the change_steps stored in the authors' files, on GPU and CPU; Table I (280 demos) cannot be reproduced from 3"
fixes: "none in the code; pip/download cell and the two cells that write to and re-read the .h5 files skipped; numpy pinned below 2"
image_size: 6.49 GB
build_minutes: 20
work_minutes: 44
date: "2026-12-29"
---

## Summary
The notebook's own cells ran unmodified on the three public recordings. All three are the WrapCandy task. The method finds 4 sub-tasks in each, in the paper's order. The cuts equal, step for step, the `change_steps` that the authors left inside the .h5 files. An independent implementation gives the same cuts. The label is `partial` because Table I and Fig. 4 use 280 demonstrations (64 of WrapCandy) and only 3 are public.
## Repository
One notebook without stored outputs, MIT licence. The recordings have no licence of their own, so they are not in the image or the repository. CLIP ViT-B-32 laion2b_s34b_b79k (MIT, 605 MB) is in the image. The imitation-learning policies are neither in the repository nor tested here.
## Steps
1. Criterion written before the first run; one amendment (cell-by-cell comparison with Fig. 4), also before it.
2. `docker/nb.py` extracts the cells at run time. Skipped: 2 (pip, download), 22 (opens the .h5 files in `r+` and replaces `change_steps`), 24 (displays them). The data were mounted read only.
3. Runs on a Quadro P3000 (62 s) and on 2 CPU cores (271 s), then ablations, sweeps, own code and synthetic gaze.
## Result
| demo | steps (10 Hz) | first pass | final cuts | stored by the authors |
|---|---|---|---|---|
| 1 | 297 | 4 | 115, 164, 233 | same |
| 2 | 321 | 5 (extra cut at 270) | 63, 108, 179 | same |
| 3 | 412 | 4 | 153, 229, 327 | same |

- **GPU and CPU:** same cuts; feature scores differ by at most 0.0004. No refinement failures.
- **Refinement:** needed for demo 2, thresholds x 1.17. Demo 2 has 4 sub-tasks only for factors 1.17 to 1.75; demos 1 and 3 for 0.19 to 2.57. **Order:** pick up the candy, place it on the towel, grasp the upper-left corner, fold, as in the paper.
- **Frames around the cuts (visual judgement):** the hand moves towards the next target right after the cuts that follow the candy pick-up and release. "Ends when completion is confirmed visually" holds less clearly at the third cut: in demos 2 and 3 the corner is hardly lifted when the gaze leaves. In demo 2 the gaze then goes first to the candy and about 1.2 s later to the opposite corner; the minimum segment merges both jumps.
- **Ablations, demos differing from the full method:** without refinement 1/3; without features 0/3; without features and refinement 1/3; without position 0/3; without position and refinement 1/3 (6 segments in demo 2). The direction agrees with Table I, but 3 demos do not support its rates. The totals of Table I add up.
- **Fig. 4 grid (w 5-30, theta_pos 25-150, position only, refined, cuts within 1 s):** all 3 demos right in 27/36 settings. Cells where the paper has at least 0.9: 20/24 right here. Cells where it has at most 0.1: 2/3 fail here too. Window 5 always fails here (the paper reports 0.84 for theta of 50 or more). In the central region (criterion C5) 10/12. **theta_feat 0.03, 0.04, 0.05:** same result over the whole grid.
- **Minimum segment (not in the paper):** 20, 30 and 40 steps work in 27/36 settings; 5 and 10 in 7 and 9; 50 and 60 in none (one true sub-task lasts 45 steps).
- **Own implementation** (own crops, float32 features, own thinning, multiplicative refinement): 0 steps of difference on all 9 cuts.

Synthetic gaze, position only, no refinement, 200 signals per case (4 transitions each):

| case | found within 3 steps | signals with a false cut |
|---|---|---|
| noise 5 px, 2 % outliers | 99.8 % | 1 % |
| noise 15 px, 5 % outliers | 98.3 % | 7 % |
| 3 blinks of 5 samples (gaze = 0) | 81 % (99.5 % within 10 steps) | 61 % (1.5 %) |
| 3 blinks of 15 samples | 69 % (77 %) | 86 % (67 %) |
| dwells of 30 steps between long ones | 88 % | 0 % |
| dwells of 25 or fewer | 47-50 % | 0-2.5 % |

The filter adds no systematic delay but looks 2 s ahead, so the method is offline. The public recordings have no zero or out-of-image gaze samples, so the blink cases are only a warning for other eye trackers. Criteria: C1 to C6 met.
## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/crumbyRobotics__GazeTaskDecomp.git
cd crumbyRobotics__GazeTaskDecomp
docker build -t gazetaskdecomp:demo .
docker run --rm --init --network none gazetaskdecomp:demo
# with the recordings (link in README.md) unpacked in <data>: whole notebook, then the same checks
docker run --rm --init --gpus all --network none -v <data>:/data:ro gazetaskdecomp:demo
```
## Limitations / notes
- **Paper against code:** theta_feat is 0.03 in the text, 0.05 in the caption of Fig. 2 and 0.04 in the notebook. The median runs over t-w/2..t+w/2 in Eq. 3 but t-w..t+w in the code (41 samples). With the half window the cuts are the same if the minimum segment stays 30; with 15 (1.5 w) every demo gets a fifth segment.
- **Minimum segment and thinning** are only in the code; in the paper `b` is the crop size. The thinning weight multiplies the scores by the thresholds instead of dividing, so the position term dominates. It changed no cut here (the own code divides).
- **Refinement** adds or subtracts 1 % of the initial threshold; Algorithm 1 multiplies by 0.99 or 1.01. When lowering, the code's thresholds are negative after 100 of its 500 iterations. In Fig. 4 the text swaps "top" and "bottom" with respect to the caption.
- Review (main session): median filter, both scores, thinning and refinement written again from the notebook's description and run on the saved gaze and CLIP features: same scores (difference below 1e-6), the same 9 cuts, first pass 4/5/4 and factor 1.17 for demo 2. The frames before and after the 9 cuts were looked at and agree with the description above. The parameter sweep and the synthetic cases were not recomputed.
- Changed at review: the raw gaze track was removed from `docker/signals.npz`, because the recordings state no licence; the demo now starts from the change scores. Run again after the change: PASS offline and PASS on the three recordings (GPU).
