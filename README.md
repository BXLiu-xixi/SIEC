# Seamless Interaction Eye Contact (SIEC)

Data for **Benchmarking and Unsupervised Adaptive Detection of Eye Contact in the Seamless Interaction Dataset** by Bingxin Liu, Yu-Yue Guo, Haibin Cai and Jianyuan Sun.

SIEC adds frame-level eye contact annotations to 65 naturalistic recordings from site V00 in the validation split of the [Seamless Interaction Dataset](https://arxiv.org/abs/2506.22554). A positive label means the visible participant appears to look towards their off-screen conversational partner. The camera view does not establish mutual eye contact.

## Guide to the paper

| Paper item | How to obtain the data |
|---|---|
| Table 1 | Group [videos.csv](videos.csv) by length in frames using the boundaries 3,600, 5,400, 7,200 and 9,000. Each boundary starts a new group. Sum the two label counts and the total frames in each group. |
| Table 2 | [Pooled confusion counts and metrics](results/pooled_metrics.csv) for all 13 methods. Round percentages to two decimal places and MCC to three. |
| Table 3 | Join [the five switches](results/component_switches.csv) to [GMM parameters](results/gmm_parameters.csv) by video ID. Use the two L2CS components for yaw, pitch and weight. [Selection decisions](results/decisions.csv) cover all 65 videos. |
| Figure 1 | Left panel uses [P0665](annotations/V00_S0522_I00000477_P0665.csv) at frame 3,139 (104.63 s). Right panel uses [P0671](annotations/V00_S0526_I00000130_P0671.csv) at frame 5,790 (193 s). Frame numbers start at zero. |
| Figure 2 | Join [P0671 annotations](annotations/V00_S0526_I00000130_P0671.csv) and [predictions](results/predictions/V00_S0526_I00000130_P0671.csv) by frame. Filter [per-video scores](results/per_video_metrics.csv) to V00_S0526_I00000130_P0671 for the BA column. |

## Dataset and evaluation

| Quantity | Value |
|---|---:|
| Videos / participants / sessions | 65 / 36 / 23 |
| Frame rate | 30 fps |
| Duration | 3.95 hours |
| Frames per video, minimum / median / maximum | 2,040 / 5,940 / 21,480 |
| Manually labelled frames | 426,900 |
| Eye contact | 312,798 (73.27%) |
| No eye contact | 114,102 (26.73%) |
| Common evaluation frames | 412,418 (96.61%) |
| Eye contact / no eye contact in evaluation | 301,848 / 110,570 |

The common evaluation mask excludes 14,482 frames for which at least one pipeline lacks a valid single-face prediction. Every frame has a manual label. The adaptive rule switches components in five recordings from four participants, covering 33,058 common frames. In the other 60 videos, adaptive and weight-based gaze predictions agree.

| Method | Pooled accuracy (%) | Pooled BA (%) | Mean video BA (%) |
|---|---:|---:|---:|
| NITEC | 65.45 | 74.67 | 72.48 |
| Chong2020 (0.9) | 63.92 | 73.55 | 71.74 |
| L2CS-Net 15° | 77.93 | 78.84 | 76.30 |
| L2CS-Net GMM by weight | 79.08 | 74.17 | 77.72 |
| L2CS-Net adaptive GMM | 86.01 | 83.22 | 84.31 |

## Reproduce the results

Run this command from the repository root with Python 3.9 or later. Only the Python standard library is required.

~~~sh
python3 verify.py
~~~

The script rebuilds all 13 prediction streams from saved scores, angles and fitted GMM parameters. It checks frame alignment, the evaluation mask, all 65 component decisions, the five switches, the confusion counts and the pooled and per-video metrics. It also prints the length distribution and the pooled BA of each method. The script uses saved model outputs and does not run the neural networks or refit the mixtures.

## File guide

Each of the following directories contains one CSV per recording. The filename stem is the source video identifier. Join files using that identifier and the zero-based frame index in the column named **frame**. Timestamps in seconds equal the frame index divided by 30, rounded to six decimal places.

| Directory | Fields |
|---|---|
| [annotations](annotations/) | Frame index, time in seconds and manual eye contact label |
| [results/estimates](results/estimates/) | Valid NITEC and Chong2020 scores, L2CS-Net gaze yaw and pitch, and 6DRepNet head yaw and pitch in degrees |
| [results/predictions](results/predictions/) | Binary predictions for 13 methods and the common evaluation mask |

A label or prediction of 1 denotes eye contact and 0 denotes no eye contact. An empty prediction or estimate is unavailable. The mask named **common_valid** is 1 when all methods return predictions on the same labelled frame. The Figure 2 timeline retains all 10,260 frames. Its BA values use the 9,833 common frames.

| File | Contents |
|---|---|
| [videos.csv](videos.csv) | Video, participant and session identifiers, fps, frame counts, class counts and evaluation coverage |
| [results/gmm_parameters.csv](results/gmm_parameters.csv) | Two components for each video and each angular model, 260 rows in total. The covariance entries use y for yaw and p for pitch, in square degrees. The fit count is shared by both components. |
| [results/decisions.csv](results/decisions.csv) | Dominant weight as a fraction, distances and spreads in degrees, selected gaze component and four BA scores per video |
| [results/per_video_metrics.csv](results/per_video_metrics.csv) | Confusion counts and eight scores for each video and method, 845 rows in total |
| [results/video_summary.csv](results/video_summary.csv) | Mean, sample standard deviation and median of per-video BA, plus video counts where the adaptive method scores higher, equally or lower |

## Evaluation protocol

- NITEC and Chong2020 classify scores at or above 0.5 and 0.9 respectively as eye contact. The constant baselines always predict contact or always predict non-contact.
- The three angular thresholds are 5°, 15° and 25°. Both absolute yaw and absolute pitch must be at or below the threshold.
- The two-component Gaussian mixtures were fitted separately to valid gaze and head pose estimates for each full recording, without manual labels. The offline fit used full covariance, diagonal regularisation of 1 deg², 10 initialisations, at most 300 EM iterations per initialisation and seed 42. Fitting required at least 30 valid frames and three distinct angle pairs.
- The weight rule selects the component with the greater fitted weight. The adaptive rule for L2CS-Net selects the alternative only if its mean is closer to the origin in the yaw-pitch plane and its spread is smaller. Spread is the square root of the covariance trace. The flag **criteria_disagree** records whether the alternative is closer. Selection uses unrounded values. Frame classification uses equal priors and a posterior threshold of 0.5.
- Eye contact is the positive class. Balanced accuracy (BA) averages recall and specificity. Macro-F1 averages the two class-specific F1 scores. MCC denotes the Matthews correlation coefficient. Scores ending in **_pct** are percentages. Undefined metrics are empty. Pooled scores use summed confusion counts. The video summary gives every recording equal weight.

## Source recordings

Obtain the recordings separately from the original dataset provider. The release contains annotations and numerical results. It excludes original video, audio, participant images and neural network weights. The source dataset is described by V. Agrawal et al. in [Seamless Interaction: Dyadic Audiovisual Motion Modeling and Large-Scale Dataset](https://arxiv.org/abs/2506.22554).
