"""
MODEL 1 — SegFormer dent/scratch segmentation.

Run (Colab or local):
    python src/train_segformer.py --config configs/segformer.yaml
    python src/train_segformer.py --config configs/segformer.yaml --resume-from Production

--resume-from <stage|version>  → fine-tune an existing model pulled from MLflow.
(omit it → train fresh from the HuggingFace base_model.)
"""

import argparse, yaml
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from transformers import SegformerForSemanticSegmentation
import mlflow

from dataset import SegDataset
from mlflow_utils import start_tracking, log_lineage

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def focal_loss(logits, target, gamma=2.0):
    ce = F.cross_entropy(logits, target, reduction="none")
    pt = torch.exp(-ce)
    return ((1 - pt) ** gamma * ce).mean()


def build_model(cfg, resume_from):
    if resume_from:
        # ── load existing weights from MLflow (fine-tune) ──
        name = cfg["registered_model_name"]
        print(f"[model] loading models:/{name}/{resume_from} from MLflow")
        return mlflow.pytorch.load_model(f"models:/{name}/{resume_from}").to(DEVICE)
    # ── fresh from HuggingFace base ──
    print(f"[model] fresh from {cfg['hyperparams']['base_model']}")
    return SegformerForSemanticSegmentation.from_pretrained(
        cfg["hyperparams"]["base_model"],
        num_labels=cfg["data"]["num_classes"],
        ignore_mismatched_sizes=True,
    ).to(DEVICE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume-from", default=None,
                    help="MLflow stage/version to fine-tune, e.g. Production or 5")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    hp = cfg["hyperparams"]

    start_tracking(cfg["experiment"])

    ds = SegDataset(cfg["data"]["images_dir"], cfg["data"]["labels_dir"],
                    cfg["data"]["img_size"])
    n_val = int(len(ds) * hp["val_split"])
    train_ds, val_ds = random_split(ds, [len(ds) - n_val, n_val])
    train_dl = DataLoader(train_ds, batch_size=hp["batch_size"], shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=hp["batch_size"])

    model = build_model(cfg, args.resume_from)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"])
    loss_fn = focal_loss if hp["loss"] == "focal" else \
        (lambda lo, t: F.cross_entropy(lo, t))

    with mlflow.start_run(run_name=cfg["run_name"]):
        log_lineage(cfg)
        mlflow.set_tag("resumed_from", args.resume_from or "scratch")

        for epoch in range(hp["epochs"]):
            model.train()
            tot = 0.0
            for img, mask in train_dl:
                img, mask = img.to(DEVICE), mask.to(DEVICE)
                logits = model(pixel_values=img).logits
                logits = F.interpolate(logits, size=mask.shape[-2:],
                                       mode="bilinear", align_corners=False)
                loss = loss_fn(logits, mask)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item()
            train_loss = tot / max(len(train_dl), 1)

            # ── validation: mean IoU over dent+scratch ──
            model.eval(); inter = union = 0
            with torch.no_grad():
                for img, mask in val_dl:
                    img, mask = img.to(DEVICE), mask.to(DEVICE)
                    logits = model(pixel_values=img).logits
                    logits = F.interpolate(logits, size=mask.shape[-2:],
                                           mode="bilinear", align_corners=False)
                    pred = logits.argmax(1)
                    for c in (1, 2):
                        inter += ((pred == c) & (mask == c)).sum().item()
                        union += ((pred == c) | (mask == c)).sum().item()
            miou = inter / union if union else 0.0

            mlflow.log_metrics({"train_loss": train_loss, "val_miou": miou}, step=epoch)
            print(f"epoch {epoch}  loss={train_loss:.4f}  val_miou={miou:.4f}")

        # ── save + register the new version ──
        mlflow.pytorch.log_model(
            model, "model",
            registered_model_name=cfg["registered_model_name"],
        )
        print("[done] model logged + registered in MLflow")


if __name__ == "__main__":
    main()
