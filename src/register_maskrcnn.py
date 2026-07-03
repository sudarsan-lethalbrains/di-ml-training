"""
MODEL 3 — MaskRCNN car-mask.

You normally do NOT train this. It's torchvision's COCO-pretrained
maskrcnn_resnet50_fpn, used as-is to mask the car. This script just REGISTERS
the pretrained weights into MLflow so serving pulls it by version like the
other two (one consistent load path for all 3 models).

Run:
    python src/register_maskrcnn.py --config configs/maskrcnn.yaml
"""

import argparse, yaml
import torchvision
import mlflow

from mlflow_utils import start_tracking, log_lineage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    start_tracking(cfg["experiment"])

    model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT").eval()

    with mlflow.start_run(run_name=cfg["run_name"]):
        log_lineage(cfg)
        mlflow.pytorch.log_model(
            model, "model",
            registered_model_name=cfg["registered_model_name"],
        )
        print("[done] pretrained maskrcnn registered in MLflow")


if __name__ == "__main__":
    main()
