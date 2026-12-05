# Core model weights (Git LFS)

| File | Model | Source path |
|---|---|---|
| `r9/best.pt` | R9 final model (best.pt = average of S5 epochs 47-49) | `outputs/r9/run/best.pt` |
| `r9/best_s4_full.pt` | R9 stage-4 weight average (SWA); 2/3 of the R9 ensemble | `outputs/r9/run/best_s4_full.pt` |
| `r9/calibrator.pt` | R9 calibrator | `outputs/r9/run/calibrator.pt` |
| `r8_seed101/best.pt` | R8 seed 101 (comparator) | `outputs/r8/seed101/best.pt` |
| `r8_seed101/calibrator.pt` | R8 seed 101 calibrator | `outputs/r8/seed101/calibrator.pt` |
| `lesion/segmenter.pt` | Lesion segmenter (lesion/quality features) | `outputs/r8/lesion/segmenter.pt` |

R9 ensemble = snap_best (`r9/best.pt`) + snap_s4best and snap_s4swa (both identical to `r9/best_s4_full.pt`).

To restore, copy each file back to its source path. Check with `sha256sum -c SHA256SUMS` (run inside `weights/`).

To clone without downloading the weights (~3.7 GB): `GIT_LFS_SKIP_SMUDGE=1 git clone ...`, then `git lfs pull --include="weights/r9/*"` to fetch only what you need.
