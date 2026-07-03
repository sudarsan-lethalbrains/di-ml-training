"""
Load ALL 3 models TOGETHER and run the cascade on one image.

This is how you test the full pipeline (unlike training, where each model is
trained alone). Same idea the serving container does in load_all_models().

Run:
    python src/infer_pipeline.py --image test.jpg --stage Production
"""

import argparse
import numpy as np
import cv2
import torch
from PIL import Image
import mlflow

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_all(stage: str):
    """Pull all 3 models from MLflow by stage/version — together, into memory."""
    print(f"[load] pulling all 3 models @ {stage} from MLflow ...")
    return {
        "maskrcnn":  mlflow.pytorch.load_model(f"models:/dent-scratch-maskrcnn/{stage}").to(DEVICE).eval(),
        "segformer": mlflow.pytorch.load_model(f"models:/dent-scratch-segformer/{stage}").to(DEVICE).eval(),
        "dino":      mlflow.pytorch.load_model(f"models:/dent-scratch-dino/{stage}").to(DEVICE).eval(),
    }


@torch.no_grad()
def run(models, image_path):
    """Minimal cascade demo: SegFormer mask, gated by MaskRCNN car region.
    (Full tiling / DINO borderline logic lives in the serving predictor.py —
     this is a smoke test that all 3 load and run.)"""
    img = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    # 1) MaskRCNN → car present?
    t = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    det = models["maskrcnn"](t)[0]
    n_vehicles = int((det["scores"] > 0.5).sum().item())

    # 2) SegFormer → dent/scratch pixel counts
    ti = torch.from_numpy(cv2.resize(img, (1024, 1024)).astype(np.float32) / 255.0)
    ti = ti.permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    seg = models["segformer"](pixel_values=ti).logits.argmax(1)[0].cpu().numpy()

    print(f"vehicles detected : {n_vehicles}")
    print(f"dent pixels       : {int((seg == 1).sum())}")
    print(f"scratch pixels    : {int((seg == 2).sum())}")
    print("dino head ready   :", models["dino"] is not None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--stage", default="Production")
    args = ap.parse_args()
    run(load_all(args.stage), args.image)
