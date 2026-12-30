# Task 1 Experiments Log — IIT Indore Campus Location Classification

> **Final Submitted Dataset Link:** *(Pending Phase 1 `v2_gold_clean` / final dataset release — will be linked to the accessible Hugging Face Dataset repository corresponding to the best-scoring accepted leaderboard submission.)*

---

## E00 — Organiser Baseline Reproduction (`TinyCNN`, Starter Dataset As-Is)

### Run Metadata & Environment
- **Date:** 2026-12-31
- **Status:** Completed (Phase 0 Reference Baseline — not uploaded to leaderboard)
- **Source Repo Commit:** `cynaptics-induction-27` @ `7c29cea0f84efff2fa484dfdedc76506a25b7ee9`
- **Command:** `HF_HUB_OFFLINE=1 .venv/bin/python reference/cynaptics-induction-27/task1/baseline/train.py --epochs 20 --device cpu`
- **Environment:** Apple M4 Pro (CPU), Python `3.12.12`, `torch==2.16.0`, `numpy==2.6.0`, `pillow==13.0.0`, `huggingface-hub==2.9.0`
- **Checker Verification (`check_submission.py --reuse-env` on folder & ZIP):** Passed (exit code `0`, `submission_uuid=c6b3d8ea-5661-53d3-ad4e-96e0cdc1f0df`, `weights_bytes=104,433`, `parameters=25,274`, `estimated_gpu_mb=238.2 MB`, `estimated_runtime_s=5.4–8.4 s` for 10,000 images; only expected warning: `torch 2.16.0 has no confirmed server match` due to empty starter-kit `allowed_versions.json`).

### Data Used
- **Source:** Official starter dataset (`Kedar-15418/Cynaptics_Spring_Inductions_2027`, `starter_dataset/manifest.csv`) — **as-is, zero cleaning, zero relabelling, zero added images**.
- **Size & Split:** **221 total images** → **174 train / 47 validation** using the baseline per-class ~20% random split (`seed=0`; classes with 1–2 images stay 100% in train, leaving **22 of 26 classes** represented in validation and **4 zero-support classes**).
- **Class Distribution:** Heavily imbalanced (10 classes with 15 images; 11 classes with ≤ 3 images totaling only 26 images; 3 single-photo classes: `campus_temple`, `ev_shed`, `suvidha_bhawan`). See full table below.

### Architecture & Training Setup
- **Architecture:** `TinyCNN` from scratch (3 blocks of `Conv2d(3×3) → ReLU → MaxPool2d(2)` with widths `16 → 32 → 64`, `AdaptiveAvgPool2d(1)`, `Linear(64, 26)` — **25,274 trainable parameters**, no BatchNorm).
- **Image Size & Preprocessing:** Direct RGB stretch resize to `64 × 64`, scaled to `[-1, 1]`.
- **Augmentation:** Random horizontal flip (`p=0.5`) on training only.
- **Optimiser / LR / Schedule:** `Adam`, constant `lr=1e-3`, `batch_size=32`, `CrossEntropyLoss`, `epochs=20`, saves final epoch weights (`weights/model.pt`).
- **Random Seed:** `0` (`random.seed(0)`, `torch.manual_seed(0)`).

### Validation Results
- **Final Train Loss (Epoch 20):** `2.565` (down slowly from `3.225` at Epoch 1; random 26-class baseline is `ln(26) = 3.258`).
- **Overall Top-1 Validation Accuracy:** **`25.53%` (`12 / 47`)** *(matches organiser reference of ~25%; 1 image = 2.13 pp)*.
- **Macro-Average Per-Class Accuracy (22 supported classes):** **`18.18%`**.
- **Predictor Smoke Test:** Passed (`47` exact labels for `47` RGB PIL images, `25.5%` matching training-time eval).

| Class | Train | Val Correct / Total | Val Accuracy |
| --- | ---: | ---: | ---: |
| `abhinandan_bhawan` | 12 | 1 / 3 | 33.3% |
| `athletic_track` | 8 | 0 / 2 | 0.0% |
| `campus_temple` | 1 | 0 / 0 | N/A (0 support) |
| `central_dining_hall` | 2 | 0 / 1 | 0.0% |
| `central_workshop` | 2 | 0 / 0 | N/A (0 support) |
| `citc` | 2 | 0 / 1 | 0.0% |
| `cricket_ground` | 2 | 0 / 1 | 0.0% |
| `ev_shed` | 1 | 0 / 0 | N/A (0 support) |
| `guest_house` | 2 | 0 / 1 | 0.0% |
| `health_centre` | 4 | 0 / 1 | 0.0% |
| `hostel` | 12 | 0 / 3 | 0.0% |
| `kendriya_vidyalaya` | 12 | 3 / 3 | 100.0% |
| `lake` | 12 | 0 / 3 | 0.0% |
| `lhc` | 10 | 0 / 3 | 0.0% |
| `lrc` | 12 | 0 / 3 | 0.0% |
| `main_gate` | 12 | 3 / 3 | 100.0% |
| `mandapam` | 2 | 0 / 1 | 0.0% |
| `nalanda` | 12 | 2 / 3 | 66.7% |
| `outdoor_courts` | 2 | 0 / 1 | 0.0% |
| `outlets` | 7 | 0 / 2 | 0.0% |
| `pod` | 12 | 0 / 3 | 0.0% |
| `shaded_walkway` | 12 | 0 / 3 | 0.0% |
| `sic` | 12 | 3 / 3 | 100.0% |
| `sports_complex` | 6 | 0 / 2 | 0.0% |
| `suvidha_bhawan` | 1 | 0 / 0 | N/A (0 support) |
| `swimming_pool` | 2 | 0 / 1 | 0.0% |

### Failure Analysis (Which Classes & Image Types Failed, and Why)
1. **Severe Majority-Class Mode Collapse:** Across all 47 validation images, `TinyCNN` only ever predicted 8 classes, sending **42 / 47 predictions (89.4%)** to just 5 starter-rich (12-train-image) classes: `nalanda` (12), `main_gate` (11), `sic` (7), `abhinandan_bhawan` (6), and `kendriya_vidyalaya` (6). Every single class with `< 12` training images scored **0.0%**, and 17 of 22 evaluated classes scored **0.0%**.
2. **Severe Underfitting & Capacity Bottleneck:** Train loss remained at `2.565` after 20 epochs—only slightly better than uniform random chance (`3.258`). Without BatchNorm, residual paths, or enough epochs/capacity, the 3-layer network cannot learn discriminative building geometry from scratch.
3. **Destructive `64 × 64` Stretch Resizing:** High-resolution portrait and landscape campus photos are squashed to `64 × 64`, wiping out architectural text/signage, window grids, pillars, and distant landmark features. Consequently, visually distinct scenes with similar gross sky/greenery/brick color palettes collapse together (e.g., `shaded_walkway → athletic_track` (2×), `citc → sic`, `hostel/guest_house/health_centre/cricket_ground → main_gate`).
4. **Unmeasurable Rare Classes:** `campus_temple`, `central_workshop`, `ev_shed`, and `suvidha_bhawan` have 0 validation images, making generalization completely blind on 4/26 classes.

### Planned Changes in Response
- **Phase 1 (Data Curation First):** Execute the overnight collection + 1-day precision curation funnel (`data_prep/01–11`) to expand all 26 classes to balanced, multi-viewpoint Gold coverage (especially the 11 Tier 1 & Tier 2 rare classes), eliminate EXIF/RGBA/MPO/duplicate issues, and publish `v2_gold_clean` to Hugging Face.
- **Phase 2 (Leakage-Free 3-Way Split):** Replace the naive random split with a connected-component capture-group `train / frozen_val / untouched_internal_test` split covering all **26 / 26 classes**.
- **Phase 3 (Architecture & Resolution Progression):** Re-run `TinyCNN` on `v2_gold_clean` (`E01`) to isolate pure data gain, then scale resolution (`64 → 128 → 224+`) and progress through `CampusCNN → ResNet → SE-ResNet → EfficientNet → ConvNeXt → RegNetY` trained strictly from scratch.
