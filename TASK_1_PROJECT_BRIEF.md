# Task 1 Project Brief — IIT Indore Campus Location Classification

Build a CNN-based classifier from scratch that identifies which of 26 predefined IIT Indore campus locations appears in a photograph. The delivered project includes an inference package, an experiment report, the exact training dataset, and code that reproduces the submitted weights.

## Part I — Official Task 1 specification

The [Task 1 specification](./cynaptics-induction-27.pdf#page=5), pp. 5–12, is the source for the requirements below. See the [official Task 1 README](https://github.com/godofwar1007/cynaptics-induction-27/blob/main/task1/README.md) for the repository version.

### 1. Objective and resources

The model receives a photograph and returns the corresponding campus location. It should generalise to unseen images, including photographs taken from different viewpoints and under different lighting conditions.

| Provided resource | Purpose |
| --- | --- |
| Labelled starter dataset | Campus photographs and their labels, supplied as-is. Inspect and prepare the data and make your own training and validation split. [Hugging Face](https://huggingface.co/datasets/Kedar-15418/Cynaptics_Spring_Inductions_2027) |
| Starter kit | A **template submission package** and a checker for validating your own package locally. [Starter kit ZIP](https://cynaptics-iitindore.vercel.app/induction/student/starter_kit.zip) |
| Organiser repository | Task statement, sample baseline, and supporting resources. [Repository root](https://github.com/godofwar1007/cynaptics-induction-27) |
| Baseline example | An end-to-end example that pulls the starter dataset from Hugging Face, trains a small CNN from scratch, and assembles the required submission layout. [Baseline directory](https://github.com/godofwar1007/cynaptics-induction-27/tree/main/task1/baseline) |

The organisers retain the hidden test set for evaluation. The test images and their labels are private.

### 2. Exact class labels and predictions

The list positions below are for reference. From each batch, return a Python list of plain strings with exactly one of these labels for each image, in the incoming order. The organisers allow multiple models to make predictions. The models and final output must satisfy the architecture, training, runtime, and interface rules.

| No. | Exact output string |
| ---: | --- |
| 1 | `abhinandan_bhawan` |
| 2 | `athletic_track` |
| 3 | `campus_temple` |
| 4 | `central_dining_hall` |
| 5 | `central_workshop` |
| 6 | `citc` |
| 7 | `cricket_ground` |
| 8 | `ev_shed` |
| 9 | `guest_house` |
| 10 | `health_centre` |
| 11 | `hostel` |
| 12 | `kendriya_vidyalaya` |
| 13 | `lake` |
| 14 | `lhc` |
| 15 | `lrc` |
| 16 | `main_gate` |
| 17 | `mandapam` |
| 18 | `nalanda` |
| 19 | `outdoor_courts` |
| 20 | `outlets` |
| 21 | `pod` |
| 22 | `shaded_walkway` |
| 23 | `sic` |
| 24 | `sports_complex` |
| 25 | `suvidha_bhawan` |
| 26 | `swimming_pool` |

### 3. Organiser guidelines and rules

**Development guidelines (PDF §4).** The organisers warn that the starter dataset alone is insufficient for good hidden-test accuracy. They recommend collecting suitable labelled photographs from other sources and treating data curation as an integral part of model development. Start with a baseline CNN and iterate on CNN architectures and training techniques. Inspect where the model fails and address weak classes with better data, architecture changes, or both. Record every experiment in `experiments.md`, including the submitted run. Explain the failures in detail and how you addressed them.

1. **Architecture.** Only CNN-based neural network architectures are allowed. Other model families, including vision transformers, are prohibited.
2. **Training.** Train from scratch. Pretrained weights of any kind, use of pretrained models, and fine-tuning a pretrained classifier are prohibited.
3. **Dataset.** You may add images and clean, relabel, or augment the starter dataset. Clearly document every change and addition. Submit the final training dataset and make training reproducible from it. Rule 3 calls for fixing the seed where reproducibility requires it. The final training-code deliverable explicitly requires a fixed seed.
4. **Hidden test set.** Attempting to access or collect the hidden test images or their labels leads to disqualification.
5. **Participant conduct.** Participants may discuss training strategies and improvement ideas. Sharing code or results with other participants is prohibited. The organisers will impose a penalty on participants found to have identical submissions.
6. **Leaderboard use.** Treat leaderboard scores as feedback for further data and training experiments, and avoid tuning your model to the leaderboard. Make your own validation split from the starter dataset to measure progress, tune the model, and select checkpoints.

### 4. Evaluation and runtime

1. Upload the submission package through the [submission platform](https://cynaptics-iitindore.vercel.app/induction/submit) or the `cynaptics` CLI.
2. The evaluator validates the ZIP, installs the packages declared in `requirements.txt` into a fresh environment, and creates `Predictor(weights_dir, device)` once for the entire run.
3. It calls `predict(images)` on batches of RGB PIL images at their original resolution.
4. It compares returned labels with the hidden ground truth and posts the score to the [leaderboard](https://cynaptics-iitindore.vercel.app/induction/leaderboard). The best-scoring accepted run determines the final model.

**Scoring.** The official metric is hidden-set top-1 accuracy, calculated as `100 × number of correct predictions / number of test images`. The Task 1 specification gives no public test-set size, class distribution, batch size, or minimum accuracy threshold.

**Failure behaviour.** An invalid class string or a list with a different length from the batch stops evaluation and yields no score. Any other output that violates the prediction contract also fails the submission. A failure to import, load, or run within the limits is marked as failed and yields no score. Failures caused by your code still count towards your submission quota. Resubmitting an identical package is rejected without using your quota.

| Item | Official limit |
| --- | --- |
| Hardware | One GPU with up to 16 GB of memory, supplied through `device`. |
| Python | 3.12 |
| Total runtime | 15 minutes for the entire hidden test run, including model loading. |
| Network | No access during evaluation. |
| Temporary files | Only under `/tmp`. |
| Accepted submissions | 3 per rolling 24 hours, one in progress at a time. |

### 5. ZIP and predictor contract

Deliver a single `submission.zip` with the following layout. `src/` is optional. See §7 for the report and training-code placement.

```text
submission.zip
├── manifest.yaml
├── predictor.py
├── requirements.txt
├── weights/
└── src/
```

| Entry | Requirement |
| --- | --- |
| `manifest.yaml` | Follow `manifest.schema.json`. Provide `schema_version: 1`, `framework` (`pytorch`, `tensorflow`, or `onnx`), `weights` (a path within `weights/`), `input_size` (`[height, width]`), and a `description` of at most 500 characters. |
| `predictor.py` | Define the `Predictor` class at the package root. |
| `requirements.txt` | List every dependency needed by the submitted inference code and pin compatible versions where possible. |
| `weights/` | Trained weights only. The supported extensions are `.pt`, `.pth`, `.ckpt`, `.safetensors`, `.onnx`, `.h5`, `.keras`, and `.bin`. |
| `src/` | Optional helper modules, such as the CNN definition. |

**Archive limits.** Up to 300 MB compressed, 1,500 MB uncompressed, 500 MB of weights, and 200 entries counting files and directories. Allowed types are source code (`.py`), config and text (`.txt`, `.yaml`, `.yml`, `.json`, `.md`), and the weight formats above. Datasets, notebooks, nested archives, symbolic links, and absolute paths are prohibited.

```python
class Predictor:
    def __init__(self, weights_dir: str, device: str):
        ...

    def predict(self, images: list) -> list[str]:
        ...
```

In `__init__`, load the trained model once from `weights_dir` and place it on the supplied `device`. In `predict`, perform all image preprocessing, including any resizing and normalisation, run inference on that device, and return only the ordered list of exact class strings. Inference runs offline. Ship every file needed to load and run the model.

### 6. Local verification and submission

Extract the starter kit and run its checker on both your submission folder and the final ZIP. From the kit directory, set `CLASSES` to the full Task 1 class list before running either check. Substitute the paths to your actual package folder and archive.

```bash
export CLASSES='[
  "abhinandan_bhawan", "athletic_track", "campus_temple",
  "central_dining_hall", "central_workshop", "citc", "cricket_ground",
  "ev_shed", "guest_house", "health_centre", "hostel", "kendriya_vidyalaya",
  "lake", "lhc", "lrc", "main_gate", "mandapam", "nalanda",
  "outdoor_courts", "outlets", "pod", "shaded_walkway", "sic",
  "sports_complex", "suvidha_bhawan", "swimming_pool"
]'
python check_submission.py submission
python check_submission.py submission.zip
```

On Windows PowerShell, use `$env:CLASSES =` followed by the same single-quoted JSON list. The checker defaults to three demo labels, so a valid campus prediction can fail with `UNKNOWN_LABEL` unless the override is set. The checker validates package format and the `Predictor` interface, and estimates runtime and memory on your CPU. **Passing the local checker does not guarantee a score.** The hidden GPU evaluation determines the official result.

Submit the verified package through the [submission platform](https://cynaptics-iitindore.vercel.app/induction/submit) or from the terminal after installing the `cynaptics` CLI as described in the [submission guide](https://cynaptics-iitindore.vercel.app/induction/guide):

```bash
cynaptics login
cynaptics init
cynaptics submit ./submission
cynaptics leaderboard
```

### 7. Final deliverables and selection

| Deliverable | Required contents |
| --- | --- |
| Model submission | The inference package with trained weights, predictor, manifest, and dependencies. |
| `experiments.md` | Every experiment, including the submitted run. For each, record data sources, dataset size and class distribution, cleaning or relabelling, architecture, optimiser, learning rate, epochs, augmentation, image size, seed, overall and per-class validation accuracy, **which classes and image types failed and why**, and **what you changed in response and whether it helped**. State every data addition or change. |
| Final dataset | The exact dataset used to train the submitted model. Include a file listing every image, its label, whether it came from the starter dataset or was added, and the source of each addition. Share the dataset via a Google Drive or Hugging Face link in `experiments.md`. The dataset stays outside the ZIP. |
| Training code | The code needed to reproduce the submitted weights from the delivered dataset, with the random seed fixed. |

The report and training code may both go inside `submission.zip` if they comply with the archive rules. Any separate delivery format for the report, dataset link, and training code is announced by the organisers on Discord.

The **best-scoring accepted submission** on the [leaderboard](https://cynaptics-iitindore.vercel.app/induction/leaderboard) is the final model. The report, dataset, **and training code** must all correspond to that submission. If the organisers cannot reproduce the submitted results from the supplied dataset and code, the submission may be disqualified.

## Part II — Verified resource details

### Starter dataset audit

The Hugging Face release stores images in class folders under `starter_dataset/`. Its `manifest.csv` has `file,label` columns with paths relative to that directory. The manifest has **221 distinct rows across all 26 classes**, including 208 `.jpg` and 13 `.png` paths. The data card notes some RGBA PNGs and multi-frame MPO images with JPEG extensions. Create your own splits from the supplied image list. The baseline README reports a download of about 92 MB. [Dataset card](https://huggingface.co/datasets/Kedar-15418/Cynaptics_Spring_Inductions_2027) · [Manifest](https://huggingface.co/datasets/Kedar-15418/Cynaptics_Spring_Inductions_2027/blob/main/starter_dataset/manifest.csv) · [Baseline README](https://github.com/godofwar1007/cynaptics-induction-27/blob/main/task1/baseline/README.md)

| Images per class | Labels with that count |
| ---: | --- |
| 1 | `campus_temple`, `ev_shed`, `suvidha_bhawan` |
| 2 | `central_workshop` |
| 3 | `central_dining_hall`, `citc`, `cricket_ground`, `guest_house`, `mandapam`, `outdoor_courts`, `swimming_pool` |
| 5 | `health_centre` |
| 8 | `sports_complex` |
| 9 | `outlets` |
| 10 | `athletic_track` |
| 13 | `lhc` |
| 15 | `abhinandan_bhawan`, `hostel`, `kendriya_vidyalaya`, `lake`, `lrc`, `main_gate`, `nalanda`, `pod`, `shaded_walkway`, `sic` |

Eleven classes have at most three images and account for 26 of the 221 entries. Each single-photo class needs additional data to contribute independent photographs to both training and validation. These counts come from manifest rows. Verify image-level duplicates and labels by inspecting the files.

### Organiser baseline

The [organiser baseline](https://github.com/godofwar1007/cynaptics-induction-27/tree/main/task1/baseline) is a working PyTorch example of download, split, training, and package assembly.

```bash
cd task1/baseline
python -m pip install -r requirements.txt
python train.py
```

Run those commands from a checkout of the organiser repository with Python 3.12. The training requirements list `torch`, `numpy`, `pillow`, and `huggingface_hub`. The package requirements omit `huggingface_hub` because downloading data is part of training. The first run fetches the dataset into `data/`. Training defaults to CUDA when available and CPU otherwise. The script accepts `--epochs` and `--device`. [Baseline README](https://github.com/godofwar1007/cynaptics-induction-27/blob/main/task1/baseline/README.md) · [Baseline training script](https://github.com/godofwar1007/cynaptics-induction-27/blob/main/task1/baseline/train.py)

| Stage | Baseline implementation |
| --- | --- |
| Split | Seed `0`. For each class with at least three rows, shuffle and hold out roughly 20%, rounding to a whole image. All rows from classes with one or two images go into training. Applied to the verified manifest, this gives **174 train / 47 validation**, with validation covering **22 of 26 classes**. |
| Input | Convert to RGB, resize directly to `64 × 64`, convert to channel-first floats, and scale values to `[-1, 1]`. Training alone applies a random horizontal flip with probability `0.5`. |
| Model | `TinyCNN` uses three `3 × 3` convolution blocks with channel widths 16, 32 and 64, ReLU, and max pooling. Global average pooling feeds a linear classifier with 26 logits. The provided definition has 25,274 trainable parameters. |
| Training | Adam, learning rate `0.001`, batch size `32`, cross-entropy, and `20` epochs by default. It prints validation accuracy each epoch and saves the final epoch’s weights. |
| Inference smoke test | Saves `submission/weights/model.pt`, reloads it through `Predictor`, predicts on the validation images, and checks the result count and label vocabulary. `src/model.py` shares model, preprocessing, and label mapping between training and inference. |

The organisers report about **25% validation accuracy** after 20 epochs on their own split. On the baseline’s 47-image holdout, a single prediction changes overall accuracy by about **2.13 percentage points**. The zero-support classes are `campus_temple`, `central_workshop`, `ev_shed`, and `suvidha_bhawan`. Treat their per-class scores as unavailable. [Baseline README](https://github.com/godofwar1007/cynaptics-induction-27/blob/main/task1/baseline/README.md) · [Model definition](https://github.com/godofwar1007/cynaptics-induction-27/blob/main/task1/baseline/submission/src/model.py) · [Predictor](https://github.com/godofwar1007/cynaptics-induction-27/blob/main/task1/baseline/submission/predictor.py)

### Starter kit, schema, and checker behaviour

The [published starter kit](https://cynaptics-iitindore.vercel.app/induction/student/starter_kit.zip) includes `INSTRUCTIONS.md`, a `submission/` template, `manifest.schema.json`, `check_submission.py`, `local_harness.py`, and 20 generated sample images for the three demo classes. Replace the template predictor, manifest settings and weights with your campus model’s files. The 20 demo images exercise the interface.

| Manifest key | Exact rule in the kit’s JSON Schema |
| --- | --- |
| `schema_version` | Required integer equal to `1`. |
| `framework` | Required value from `pytorch`, `tensorflow`, `onnx`. |
| `weights` | Required string beginning with `weights/`. The checker also verifies that it resolves to a non-empty file with an allowed weight extension in the package. |
| `input_size` | Required array of exactly two positive integers in height, width order. |
| `description` | Required string of at most 500 characters. |

The manifest is an object. The kit warns on unknown keys. It accepts either the required files at the ZIP root or a single wrapper folder containing them. Its local harness passes the package’s `weights/` directory to the constructor. For example, the organiser baseline declares `weights/model.pt` and opens `model.pt` relative to the `weights_dir` argument. The filename and extension depend on your framework and checkpoint.

Use Python 3.12 and `uv` for the checker. From the extracted kit directory, create and activate a Python 3.12 virtual environment (use `.venv\Scripts\Activate.ps1` on Windows PowerShell), then install its dependencies.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install PyYAML jsonschema psutil
```

The checker uses a fresh environment to install the submission requirements and Pillow. The optional `--reuse-env` flag skips installation when the active environment already has Pillow and the model dependencies. The checker writes `check_report.json`. Its memory estimate uses peak CPU process-tree memory plus twice the weights size. Its timing estimate extrapolates CPU sample inference using a configurable image count. The kit defaults to 10,000 images for that estimate and a batch size of 16 for its local harness. The official test count and batch size are unspecified.

## Part III — Optional implementation plan and analysis

### 1. Run the baseline and capture a reference

Record the source revision, package versions, dataset revision, split assignments, seed, model settings, and observed validation result. Verify that the saved model loads from the assembled submission directory. Keep the baseline experiment in the report so later results have a reference. For PyTorch, share deterministic preprocessing between validation and inference, call `eval()` on the loaded model, and run predictions under `torch.inference_mode()`.

### 2. Collect and curate independent photos

1. **Audit the supplied files.** Check that manifest paths exist, images decode, and labels belong to the 26-class list. Inspect mislabeled or ambiguous scenes, sideways images, tiny images, and duplicates. Write down what was kept, fixed, relabelled, or removed and why.
2. **Capture new evidence by class.** Start with the classes with the least coverage. Photograph identifiable building fronts, approaches, or other recognisable features from distinct positions, distances, and lighting conditions. Multiple frames from one burst represent one capture group. Where suitable, use trusted, reusable public campus photos with confirmed labels and record the exact source for each.
3. **Version the data.** Keep a per-image manifest with a stable relative path, label, and provenance. Recommended extra fields are capture group, split, and an image checksum. Record original sources for added images and preserve relabel or removal decisions in a change log. If any transformations create new stored files, record their original images and keep related copies together. For on-the-fly augmentation, record its settings in the training configuration.

### 3. Freeze a validation set

Hold out independent capture groups while keeping class coverage as broad as practical. Group exact and near duplicates, cropped copies, or photos from the same burst before you split. A random per-image split can put almost the same view on both sides and inflate the score. Make the grouping and splits explicit in a saved manifest.

Keep the same validation set across direct comparisons. For the first data experiment, score both the starter-only model and the expanded-dataset model on the same independent holdout, provided no image or related capture from that holdout was used to train either model. When you refresh the holdout, label it as a different evaluation set and rerun relevant controls. Aim for several independent validation photos per class where feasible, and report the support for each class so that low-count results are interpretable.

### 4. Run focused experiments and inspect errors

| Run | Change to isolate | Evidence to collect |
| --- | --- | --- |
| A | Reproduce the official baseline. | Accuracy on its split, class coverage, and package smoke test. |
| B | Add cleaned and diversified data while keeping the CNN and settings fixed. | Paired results on the frozen holdout, especially the low-count classes. |
| C | Test a larger image size such as 128 pixels or an aspect-ratio-preserving resize. Try each independently when practical. | Whether location cues survive resizing, and the change in accuracy, memory, and latency. |
| D | Compare the best small CNN with a compact, randomly initialised residual CNN, or evaluate an augmentation change while holding the architecture fixed. | Whether extra capacity or stronger training improves errors seen in the previous run. |
| E | If rare-class errors persist, try class-weighted cross-entropy or balanced sampling, changing one at a time. | Overall top-1 plus each affected class’s accuracy and support. Select a single model first. Consider a small ensemble only if it improves the same holdout and stays within limits. |

Report top-1 and per-class accuracy with correct/total counts. A confusion matrix is an optional diagnostic. Row-normalising it shows where each true class is sent. Macro-average per-class accuracy is another optional diagnostic for imbalanced data. State which classes have validation support when reporting it. Use top-1 as the main comparison because it is the official scoring metric.

Use actual mistakes to drive the next experiment. The examples below are hypotheses to test against validation images.

| Observed error pattern to check | Next action if confirmed |
| --- | --- |
| Similar buildings or sports areas are confused. | Review the labels and discriminating features. Add independent photos from viewpoints that expose those features. |
| Far-away scenes fail while close-ups work. | Preserve more spatial detail through resolution or resizing. Add distant views and check that crops retain location cues. |
| Low light, glare, or shadows change predictions. | Collect underrepresented lighting conditions, then compare a realistic brightness or contrast augmentation. |
| Signs, borders, or a shared background dominate predictions. | Compare examples across cameras or capture groups and add scenes with varied framing. Check whether flips distort important signage. |
| Training accuracy rises while validation stalls. | Review duplicate grouping and data quality, then test augmentation, weight decay, or a smaller CNN. |

### 5. Freeze and verify a release candidate

Choose the checkpoint using the frozen local validation set. Save the dataset snapshot, split manifest, labels, model configuration, training command, seed, package versions, checkpoint, and validation results under one experiment ID. Re-run the training procedure from the saved dataset and verify the reported result. Note the hardware and any repeatability limits, since a fixed seed alone does not guarantee bit-identical results across different devices or software versions.

Load the exact package in a fresh Python 3.12 environment with only the declared inference dependencies. Test a one-image batch, a mixed-resolution batch, and a multi-image batch with a known input order. Compare the output count and strings, and check that the packaged predictor agrees with the training-time evaluation pipeline on the same images. Run the official checker on the folder and ZIP. Measure end-to-end loading and inference when compatible GPU hardware is available.

### Experiment record template

Use one entry per run in the required `experiments.md`. Capture enough detail to repeat the run and compare it with the previous one.

| Field | What to record |
| --- | --- |
| Dataset and lineage | Dataset version, sources, train/validation counts by class, data additions, removals, cleaning and relabelling, and the saved split. |
| Training | CNN and input dimensions, optimiser, learning rate and schedule if used, epochs, batch size, augmentation, seed, and checkpoint-selection method. |
| Results | Correct/total and top-1 overall and by class. Mark classes with zero validation images as unavailable. |
| Failure analysis | True label, predicted label, and image type for representative errors. Describe likely causes, then record what changed and whether follow-up results improved on the same holdout. |
| Reproduction | Training command, dependencies, artifact/checkpoint ID, and a link to the delivered dataset for the final run. |

### Project completion checklist

- [ ] Save the curated dataset, image provenance, change log, and independent split.
- [ ] Train the baseline and improved scratch CNN. Document every run and the classes and image types that fail.
- [ ] Reproduce the selected weights and validation result from the delivered data, training code, and fixed seed.
- [ ] Test the folder and final ZIP locally, including the predictor’s output count, labels, order, and offline loading.
- [ ] Match the report, dataset link and training code to the best-scoring accepted package.
