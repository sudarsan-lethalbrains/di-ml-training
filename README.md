# di-ml-training

Training/experiment repo for the LethalBrains dent-&-scratch pipeline.
**Logic lives in `src/*.py` (versioned in git). Colab only runs it. Models go to MLflow. Data goes to DVC/S3.**

The serving side (SageMaker endpoints, Lambdas) lives in the separate `di-ml-uber-poc` repo. This repo is only *how models get made and versioned*.

---

## The 3 models

| # | Model | File | What it does |
|---|-------|------|--------------|
| 1 | **SegFormer-b2** | `src/train_segformer.py` | semantic segmentation → dent/scratch pixels |
| 2 | **DINOv2 + head** | `src/train_dino.py` | TP/FP refiner on borderline detections (kills false positives) |
| 3 | **MaskRCNN** | `src/register_maskrcnn.py` | car mask (COCO-pretrained, not trained — just registered) |

Each is **trained separately** and lands in MLflow as its own registered model:
`dent-scratch-segformer`, `dent-scratch-dino`, `dent-scratch-maskrcnn`.

---

## Layout

```
configs/         hyperparameters (edit these, never hardcode in .py)
src/             all training + inference logic
  mlflow_utils.py   shared MLflow setup + lineage tagging
  dataset.py        labelme→mask (seg) and crop loaders (dino)
  train_segformer.py / train_dino.py / register_maskrcnn.py
  infer_pipeline.py load all 3 together, run the cascade
notebooks/
  colab_runner.ipynb  the thin launcher you actually open in Colab
requirements.txt  PINNED deps
```

Data (`data/`) and weights (`*.pth`) are **git-ignored on purpose** — they live in DVC/S3 and MLflow.

---

## How each dev works — answers to the common questions

### Q: "I'm working on model 1 (SegFormer). How do I use it?"
1. Open `notebooks/colab_runner.ipynb` in Colab.
2. Run cells 1–4 (secrets, clone, install, `dvc pull`).
3. Edit `configs/segformer.yaml` to set your hyperparams (or `src/train_segformer.py` for logic).
4. Run:
   ```bash
   python train_segformer.py --config ../configs/segformer.yaml
   ```
5. It auto-logs params/metrics/model to MLflow. Check the MLflow UI for your run.

### Q: "How do I load model 2 (DINOv2) in Colab?"
Same launcher, different script:
```bash
python train_dino.py --config ../configs/dino.yaml
```
DINO's backbone is pulled from `torch.hub` (frozen); only the head trains.

### Q: "How about model 3 (MaskRCNN)?"
You don't train it — you register the pretrained one so serving loads it uniformly:
```bash
python register_maskrcnn.py --config ../configs/maskrcnn.yaml
```

### Q: "I want to load all 3 together (test the whole pipeline)"
Training = one model at a time. **Inference = all 3 loaded together** (they form a cascade):
```bash
python infer_pipeline.py --image ../data/.../test.jpg --stage Production
```
`load_all()` pulls all three from MLflow into memory at once — same as the serving container.

### Q: "I want to TWEAK something (trial & error)"
1. Edit `configs/segformer.yaml` (e.g. `loss: cross_entropy` → `loss: focal`) and put a `notes:` line saying why.
2. Re-run the train command. New run appears in MLflow, tagged with your name + git commit + the note.
3. Compare against previous runs in the MLflow UI (sort by `val_miou` / `val_acc`). Losers stay logged so nobody re-tries them.
4. When a change is a keeper: **commit it** so the run is reproducible (uncommitted runs get flagged `git_dirty=True`).

### Q: "I want to continue from an existing model, not start fresh"
Add `--resume-from`:
```bash
python train_segformer.py --config ../configs/segformer.yaml --resume-from Production
```
Loads the current Production model from MLflow, keeps training, saves a **new version** (old one untouched).

---

## Two devs, two methodologies (e.g. glare removal)

```
dev A → branch: glare-removal-unet       edits src/, trains, logs to MLflow
dev B → branch: glare-removal-diffusion  edits src/, trains, logs to MLflow
```
Both point at the **same central MLflow**. Compare `unet` vs `diffusion` runs on metrics → merge the winning branch → register as Production. One MLflow for the whole org — that's what makes cross-dev comparison possible.

---

## Where things live

| Thing | Where | Pulled by |
|-------|-------|-----------|
| Code | this git repo | `git clone` |
| Data | S3 (DVC) | `dvc pull` |
| Models | S3 (MLflow) | `mlflow.pytorch.load_model` |
| MLflow server | ONE instance in AWS ap-south-1 (SageMaker managed MLflow) | `MLFLOW_TRACKING_URI` |

**Local testing with no server:** if `MLFLOW_TRACKING_URI` is unset, runs log to a local `./mlruns` folder — so you can try everything in Colab before the real server exists.

---

## Rules (what makes this "production")

1. **If it's not logged in MLflow, it didn't happen.** No laptop-only metrics.
2. **Params in `configs/*.yaml`, never hardcoded.** So changes are diffable.
3. **Commit before a keeper run** — reproducibility needs the git commit.
4. **Never overwrite a model** — training always saves a *new* MLflow version.
5. **Colab runs code, git holds code.** Don't paste logic into cells.
