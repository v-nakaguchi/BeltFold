# BeltFold

Code, trained networks, stop frames with hand-drawn outlines and per-egg records of the article

> V. M. Nakaguchi and T. Ahamed. BeltFold: A New Conveyor Motion Deblurring Method for Improving Real-Time Deep Learning-based Egg Grading Systems. Submitted to *AgriEngineering* (MDPI).

BeltFold removes the motion blur of objects carried on a conveyor. It measures the shift of the belt between two frames by phase correlation, reads the exposure duty cycle of the camera from the video, and so knows the blur length of every frame. Each frame is resampled along the belt to one fixed blur length, a small network (0.70 million parameters) removes the blur, and the frame is resampled back for an unchanged instance segmenter.

The repository holds what is needed to check the numbers of the article and to run the method on the frames of the study: the code, the trained BeltFold networks of every fold, the sharp stop frames of both videos with the egg outlines drawn by hand, and the fold assignments. The per-egg records behind every table are attached to the release as one archive.

## Contents

| Path | Content | Files |
| --- | --- | --- |
| `beltfold/`, `train.py` | the method as a Python package, and its training | 16 |
| `tools/` | training of the compared networks, scoring, timing, and the batch files with the exact command lines of the study; `tools/restorers/` holds the wrappers that called the compared methods | 43 |
| `tools/data/` | 29 sharp stop frames (9 of video 2, 20 of video 3), 28 files with 611 egg outlines drawn by hand, the segmenter's silhouettes of the same frames, and the fold assignments | 88 |
| `runs/` | the trained BeltFold network of each of the five folds of video 2 and of video 3, and the two networks used in the transfer test; each with its settings (`args.json`) | 24 |
| `analysis/` | statistics from the per-egg records | 7 |
| `tests/` | unit tests | 1 |
| `BeltFold_records.zip`, attached to the release | `experiments/results/`: per-egg records of every method under synthetic and real blur, timing, audit of the live path, and the statistics computed from them | 444 |

The records are not part of the file tree because of their size. To use them, download `BeltFold_records.zip` (135 MB) from the Releases page of this repository and unpack it in the root of the repository. It creates the folder `experiments/results/` (650 MB).

## What is not included

- The two recordings of the grading line (23.7 and 29.6 min) and the moving frames around the conveyor stops. The test on real blur, the audit of the live path and the sustained timing need them; their results are in the records.
- The weights of the RF-DETR instance segmenter of the line, through which the article reads every outline. The segmenter's silhouettes of the sharp frames and all of its readings on the blurred and restored frames are in the records. `tools/my_segmenter.py` shows how it was called; `tools/shape_eval.py` uses a classical segmenter when no segmenter is given, which shows the pipeline but does not reproduce the figures of the article.
- The networks trained for comparison and the code and published weights of NAFNet, DeblurGAN-v2, FFTformer and ESTRNN, which are available from their authors (references 21 to 24 of the article). The wrappers that called them are in `tools/restorers/`.

These materials are available from the corresponding author on reasonable request.

## Requirements

Python 3.10 or later with the packages of `requirements.txt` (PyTorch, NumPy, OpenCV, scikit-image; `pytest` for the tests; SciPy for `analysis/`). The study ran on Windows with PyTorch 2.13 and an NVIDIA RTX 4070 SUPER. The tests and the commands below were also run on Linux with Python 3.13 and PyTorch 2.16 on a CPU.

## Getting started

Download the repository (button "Code", then "Download ZIP") or clone it. All commands are given from the root of the repository.

Run the unit tests (46 tests):

    python -m pytest tests -q

Rebuild the folds of both videos from the stop frames. This writes the training and test folders of each fold and reproduces the assignment of `tools/data/cv_v2/folds.json` and `tools/data/cv_v3/folds.json`:

    python tools/cv_stops.py folds --frames tools/data/sharp_clean tools/data/sharp_test --masks tools/data/sharp_masks_clean tools/data/sharp_masks_test --folds 5 --out tools/data/cv_v2 --belt-axis y --object-size 150 --check --track-exclude 15
    python tools/cv_stops.py folds --frames tools/data/sharp_v3 --masks tools/data/sharp_v3_masks --folds 5 --out tools/data/cv_v3 --belt-axis y --object-size 51 --check --require-truth

Blur the test stops of one fold with a known length and restore them with the network of that fold, which never saw them:

    python tools/evaluate.py --ckpt runs/cv3_beltfold_1/ckpt.pt --sharp-dir tools/data/cv_v3/fold1/test --belt-axis y --blur 6 --object-size 51

On the eggs this prints about 18.9 dB for the blurred frames and 24.2 dB after BeltFold. A 650 × 720 px frame takes a fraction of a second on a CPU.

Train a network as in the study (40,000 iterations, between one and two hours on the GPU named above):

    python train.py --preset M --L-star 6 --iters 40000 --batch 16 --crop-h 192 --crop-w 192 --workers 4 --ell-min 2.5 --ell-max 11 --belt-axis y --sharp-dir tools/data/cv_v3/fold1/train --occ-dir tools/data/cv_v3/fold1/train_masks --w-occ 0 --w-egg 2 --out runs/my_run --overwrite

Recompute the statistics of the article from the per-egg records, after unpacking `BeltFold_records.zip` (the results are written to `experiments/results/statistics/` and are identical to the files stored there):

    python analysis/real_blur.py cv2
    python analysis/real_blur.py cv3
    python analysis/development_stops.py
    python analysis/told_length_synthetic.py v2 v3
    python analysis/told_length_real.py
    python analysis/ablation.py v2 v3
    python analysis/supplement.py

`tools/infer_video.py` runs the whole method on a video or a camera: shift measurement, blur length, resampling, network, resampling back.

## The data

`tools/data/sharp_clean` and `tools/data/sharp_test` hold the nine stop frames of video 2 (the 1640 × 1080 px region of the frame that shows the belt), `tools/data/sharp_v3` the 20 stop frames of video 3 (650 × 720 px). The number in a file name is the frame number of the stop in its video. A stop frame is the frame at which the conveyor stood still, so it is sharp; the frame `0016560` of video 2 shows the empty conveyor and is used for training only.

Beside each frame with eggs lies a JSON file of labelme 5.5.0 with the outlines drawn by hand, one shape with the label `egg` per egg: polygons in `sharp_test` and `sharp_v3`, masks in `sharp_clean`. The files hold 58 outlines on video 2 and 553 on video 3. The study uses the 57 and 552 of them that belong to an egg of the reference set (60 eggs on video 2, 644 on video 3).

`sharp_masks_clean`, `sharp_masks_test` and `sharp_v3_masks` hold, for each frame, the silhouettes that the segmenter of the line returned on the sharp frame (8-bit images, 255 on the eggs). They weight the eggs in the training loss and mark the egg pixels for the PSNR.

`cv_v2/folds.json` and `cv_v3/folds.json` give the test stops and the training stops of each of the five folds.

## The trained networks

`runs/cv2_beltfold_1` to `runs/cv2_beltfold_5` and `runs/cv3_beltfold_1` to `runs/cv3_beltfold_5` are the networks of the five folds of video 2 and video 3. Each was trained on the stop frames of the other four folds and is tested on the stops of its own fold. `runs/clean_1` was trained on the seven training stops of the development split of video 2 and is the network tested on video 3 in the transfer test; `runs/v3all_beltfold` was trained on the 20 stops of video 3 and is the network tested on video 2. `beltfold.model.load_checkpoint` reads a checkpoint.

## The records and the tables of the article

| Table of the article | Files in `experiments/results/` | Written by |
| --- | --- | --- |
| Table 3, outlines and PSNR under synthetic blur | `cv2_summary_all.json`, `cv3_summary_all.json`; per egg: `cv2/pooled_<method>_records.json`, `cv3/pooled_<method>_records.json` | `tools/cv_stops.py`, `tools/shape_eval.py` |
| Table 4, real blur at the conveyor stops | `statistics/real_cv2.json`, `statistics/real_cv3.json`; per reading: `cv2/pooled_track_<method>_records.json`, `cv3/pooled_track_<method>_records.json` | `tools/track_eval.py`, `analysis/real_blur.py` |
| Table 5, eggs put into another size class | `grading_eval_cv3_all.json`, `grading_eval_cv3_all_human.json`, `grading_eval_cv2_all_real_near_rest.json`, `grading_eval_cv3_all_real_near_rest.json` | `tools/grading_eval.py` |
| Table 6, time per frame | `rev1/time_v2_*.json`, `rev1/time_v3_*.json`, `rev1/time_like_v2.json`, `rev1/time_like_v3.json`, `rev1/time_fold_v2.json`, `rev1/time_fold_v3.json` | `tools/time_methods.py`, `tools/time_like.py`, `tools/time_fold.py` |
| Supplementary Tables S1, S3 to S5, S7, S13 | `statistics/supp.json` | `analysis/supplement.py` |
| Supplementary Table S6, networks trained on the other video | `cv2/pooled_<method>_other_records.json`, `cv3/pooled_<method>_other_records.json` and the files with `track` | `tools/cv_stops.py` |
| Supplementary Table S9, blur length told wrong | `statistics/sens_synthetic.json`, `statistics/sweep_real_v2.json`; `rev1/records_told<factor>_*`, `rev1/track_lam<factor>_*` | `analysis/told_length_synthetic.py`, `analysis/told_length_real.py` |
| Supplementary Table S10, audit of the live path | `rev1/audit_v2.json`, `rev1/audit_v3.json` | `tools/audit_stream.py` |
| Supplementary Table S11, sustained loop | `rev1/stream_v2_normal_a.json`, `rev1/stream_v2_normal_b.json`, `rev1/stream_v3_normal_a.json`, `rev1/stream_v3_normal_b.json` | `tools/stream_bench.py` |
| Supplementary Table S12, BeltFold without resampling | `statistics/native.json`; `rev1/*native*`, `rev1/*out*` | `tools/train_fold_native.py`, `analysis/ablation.py` |
| Supplementary Table S14, learning rates | `lrsel/` | `tools/finetune.py` |

The folders `cv2/` and `cv3/` hold the cross-validation on video 2 and on video 3, `rev1/` the tests added in the revision of the article, `lrsel/` the choice of the learning rates, and `statistics/` what the scripts of `analysis/` write.

In a record of synthetic blur (`pooled_<method>_records.json`), `blur` holds one list per blur length in pixels. Each entry is one reference egg: `frame` and `egg` identify it, `truth` holds what the segmenter read on the sharp frame (area, length, width, shape index, extent along and across the belt, centre), `human` the same quantities of the hand-drawn outline where one exists, and `methods` what the segmenter read on the blurred frame and on the frame restored by each method.

In a record of real blur (`pooled_track_<method>_records.json`), `silhouettes` holds the readings of the moving eggs: `stop`, `frame` and `egg` identify a reading, `ell` is the blur length told for that frame, the fields with `ref` describe the same egg at rest, and `extent_along`, `extent_across`, `length`, `width` and `area_pct` are the differences of the moving egg from the egg at rest. `input` is the raw frame, `standing` the standing frames of the same stops.

Method names in file names: `beltfold`, `told` and `blind` (the two networks of the same size; among the real-blur files, `own` holds BeltFold and the blind network), `nafnet_ft` and `dgan_ft` (fine-tuned), `wiener_fit` and `rl_fit` (classical filters with fitted settings), `nafnet_pub`, `nafnet64_pub`, `dgan_pub`, `fftformer_pub` and `estrnn_pub` (published weights), `native` (BeltFold without resampling), `resample` (resampling without the network). The ending `other` marks a network trained on the other video. Inside the files BeltFold is called `network`, and the told and the blind network `blind_net`.

## A note on names

Videos 2 and 3 were filmed with one smartphone in two set-ups that differ in resolution, scale and view. Where a comment in the code, a label in a record or a file name says "camera" or "other camera", it means "video" or "the other video". `cv2` and `cv3` in the names stand for the cross-validation on video 2 and on video 3.

## Licence

Code, trained networks, frames, outlines and records are licensed under the Creative Commons Attribution-NonCommercial 4.0 International licence (CC BY-NC 4.0), see `LICENSE.txt`. For a commercial use, please write to the corresponding author.

## Citation

Please cite the article given at the top (see `CITATION.cff`, or "Cite this repository" on the page of the repository).
