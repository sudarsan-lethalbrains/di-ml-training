"""
MODEL 2 — DINOv2 + linear head, TP/FP classifier.

Frozen dinov2_vitb14 backbone (features) + trainable LinearClassifier head.
Matches the serving code in di-ml-serving/.../predictor.py.

Run:
    python src/train_dino.py --config configs/dino.yaml
    python src/train_dino.py --config configs/dino.yaml --resume-from Production
"""

import argparse, yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import mlflow

from dataset import DinoCropDataset
from mlflow_utils import start_tracking, log_lineage

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class LinearClassifier(nn.Module):
    def __init__(self, feat_dim: int, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(512, 128),      nn.ReLU(),             nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume-from", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    hp = cfg["hyperparams"]

    start_tracking(cfg["experiment"])

    ds = DinoCropDataset(cfg["data"]["crops_dir"], cfg["data"]["img_size"])
    n_val = int(len(ds) * hp["val_split"])
    train_ds, val_ds = random_split(ds, [len(ds) - n_val, n_val])
    train_dl = DataLoader(train_ds, batch_size=hp["batch_size"], shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=hp["batch_size"])

    # ── frozen backbone (feature extractor) ──
    backbone = torch.hub.load("facebookresearch/dinov2", hp["backbone"]).to(DEVICE).eval()
    for p in backbone.parameters():
        p.requires_grad = False
    feat_dim = backbone.embed_dim

    # ── head: fresh, or resumed from MLflow ──
    if args.resume_from:
        name = cfg["registered_model_name"]
        print(f"[model] loading head models:/{name}/{args.resume_from}")
        ckpt = mlflow.pytorch.load_model(f"models:/{name}/{args.resume_from}")
        classifier = ckpt.to(DEVICE)
    else:
        classifier = LinearClassifier(feat_dim, cfg["data"]["num_classes"]).to(DEVICE)

    opt = torch.optim.AdamW(classifier.parameters(), lr=hp["lr"])
    loss_fn = nn.CrossEntropyLoss()

    with mlflow.start_run(run_name=cfg["run_name"]):
        log_lineage(cfg)
        mlflow.set_tag("resumed_from", args.resume_from or "scratch")
        mlflow.log_param("feat_dim", feat_dim)

        for epoch in range(hp["epochs"]):
            classifier.train()
            tot = 0.0
            for img, label in train_dl:
                img, label = img.to(DEVICE), label.to(DEVICE)
                with torch.no_grad():
                    feats = backbone(img)
                logits = classifier(feats)
                loss = loss_fn(logits, label)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item()
            train_loss = tot / max(len(train_dl), 1)

            classifier.eval(); correct = total = 0
            with torch.no_grad():
                for img, label in val_dl:
                    img, label = img.to(DEVICE), label.to(DEVICE)
                    pred = classifier(backbone(img)).argmax(1)
                    correct += (pred == label).sum().item()
                    total += label.numel()
            val_acc = correct / total if total else 0.0

            mlflow.log_metrics({"train_loss": train_loss, "val_acc": val_acc}, step=epoch)
            print(f"epoch {epoch}  loss={train_loss:.4f}  val_acc={val_acc:.4f}")

        mlflow.pytorch.log_model(
            classifier, "model",
            registered_model_name=cfg["registered_model_name"],
        )
        print("[done] dino head logged + registered")


if __name__ == "__main__":
    main()
