# Detector comparison: published human reference

Reference: 194 covers; 141 with faces; 329 boxes. Statuses: {'reviewed': 194}.
Follow-up: 0; unset scene fields: 0.
Scored: 194 covers (141 face / 53 no-face), 329 boxes. Excluded unresolved geometry: 0; smoke limit: None.
Detections: fresh detector execution.

Exploratory tuning agreement on the same covers used for threshold selection; not held-out accuracy. No detector choice is adopted (F006). Single-reviewer reference; inter-rater reliability unmeasured.

Selection rule: Per variant: threshold with the highest balanced accuracy (BA), first in sweep order on ties. Within a detector family, then across families: candidates are those within 0.01 BA of the best; pick the highest rho_P (Spearman of largest-face P vs reference, P = 0 without a face), then higher BA. Primary = first family, robustness = second family, third family rejected.

| variant | candidate role | threshold | missed covers | false covers | BA | largest IoU≥0.5 hit | count MAE | P MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mtcnn |  | 0.95 | 9 | 0 | 0.968 | 0.879 | 0.247 | 0.0231 |
| scrfd |  | 0.65 | 10 | 2 | 0.946 | 0.887 | 0.186 | 0.0277 |
| yunet | rejected | 0.85 | 20 | 3 | 0.901 | 0.787 | 0.392 | 0.0422 |
| mtcnn_pad0.15 | primary | 0.97 | 6 | 0 | 0.979 | 0.879 | 0.237 | 0.0143 |
| scrfd_pad0.15 |  | 0.7 | 8 | 1 | 0.962 | 0.915 | 0.232 | 0.0197 |
| mtcnn_pad0.3 |  | 0.97 | 8 | 0 | 0.972 | 0.865 | 0.263 | 0.0162 |
| scrfd_pad0.3 | robustness | 0.6 | 3 | 3 | 0.961 | 0.929 | 0.191 | 0.0124 |

All-face matching uses one-to-one assignment at IoU≥0.5. Counts alone cannot detect a wrong-person box.

| variant | detected faces | matched faces | precision | recall |
|---|---:|---:|---:|---:|
| mtcnn | 287 | 282 | 0.983 | 0.857 |
| scrfd | 299 | 294 | 0.983 | 0.894 |
| yunet | 261 | 256 | 0.981 | 0.778 |
| mtcnn_pad0.15 | 285 | 283 | 0.993 | 0.860 |
| scrfd_pad0.15 | 286 | 285 | 0.997 | 0.866 |
| mtcnn_pad0.3 | 282 | 279 | 0.989 | 0.848 |
| scrfd_pad0.3 | 298 | 294 | 0.987 | 0.894 |

Paired bootstrap: 2000 draws, seed 42; fixed selected thresholds. Intervals exclude threshold/padding selection uncertainty. `n_valid` records defined resamples; `share_gt0` is not a p-value.

| comparison | metric | difference | 95% conditional interval | valid draws |
|---|---|---:|---|---:|
| unpadded mtcnn-scrfd | BA | 0.022 | [-0.008, 0.059] | 2000/2000 |
| unpadded mtcnn-scrfd | rho_P | 0.072 | [-0.012, 0.163] | 2000/2000 |
| unpadded mtcnn-scrfd | largest_hit | -0.007 | [-0.061, 0.044] | 2000/2000 |
| unpadded mtcnn-yunet | BA | 0.067 | [0.031, 0.108] | 2000/2000 |
| unpadded mtcnn-yunet | rho_P | 0.223 | [0.096, 0.364] | 2000/2000 |
| unpadded mtcnn-yunet | largest_hit | 0.092 | [0.029, 0.158] | 2000/2000 |
| selected primary-robustness | BA | 0.018 | [-0.014, 0.056] | 2000/2000 |
| selected primary-robustness | rho_P | -0.002 | [-0.090, 0.083] | 2000/2000 |
| selected primary-robustness | largest_hit | -0.050 | [-0.104, 0.000] | 2000/2000 |

Reproducibility: `manifest.json` records executed config, source/package/weight hashes, input hashes, detection origin and only this run’s artifacts. `reference_snapshot.csv` includes every face box; `per_image.csv` localizes disagreements.
