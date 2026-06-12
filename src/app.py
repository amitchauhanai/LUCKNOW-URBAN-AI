from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from pathlib import Path
import io
import base64
import numpy as np
from PIL import Image
import torch

app = FastAPI(title="LUCKNOW-URBAN-AI Inference API")


class PredictResponse(BaseModel):
    areas_ha: dict
    mask_base64: str


def load_model(checkpoint_paths=None, device=None):
    from transformers import SegformerForSemanticSegmentation
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = None
    if checkpoint_paths:
        for p in checkpoint_paths:
            if Path(p).exists():
                ckpt = torch.load(p, map_location=device)
                break

    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b5-finetuned-ade-640-640",
        num_labels=6,
        ignore_mismatched_sizes=True,
    )

    if isinstance(ckpt, dict) and "model_state" in ckpt:
        state = ckpt["model_state"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt

    if state is not None:
        model.load_state_dict(state, strict=False)

    model.to(device)
    model.eval()
    return model, device


# try common checkpoint locations
CKPT_CANDIDATES = [
    "experiments/segformer_b5/last.pth",
    "lucknow_full_10ep.pth/last.pth",
    "lucknow_full_10ep.pth/best.pth",
    "lucknow_segformer_10ep.pth",
]

MODEL, DEVICE = load_model(CKPT_CANDIDATES)


def preprocess_image_bytes(data) -> (torch.Tensor, tuple):
    img = Image.open(io.BytesIO(data)).convert("RGB")
    orig_size = img.size
    img = img.resize((512, 512))
    arr = np.array(img).astype(np.float32) / 255.0
    # normalize as in training
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    arr = (arr - mean) / std
    tensor = torch.tensor(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    return tensor, orig_size


def colorize_mask(mask):
    # RGB colors for classes
    colors = {
        0: (0, 0, 0),
        1: (220, 20, 60),
        2: (255, 165, 0),
        3: (30, 144, 255),
        4: (34, 139, 34),
        5: (181, 101, 29),
    }
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for k, v in colors.items():
        out[mask == k] = v
    return out


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    try:
        tensor, orig_size = preprocess_image_bytes(data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    with torch.no_grad():
        out = MODEL(pixel_values=tensor)
        logits = out.logits
        logits = torch.nn.functional.interpolate(logits, size=(512, 512), mode="bilinear", align_corners=False)
        pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    # resize back to original
    pred_resized = np.array(Image.fromarray(pred).resize(orig_size, resample=Image.NEAREST))
    areas = {}
    pixel_area = 100.0
    for c in range(6):
        areas[f"class_{c}"] = int((pred_resized == c).sum() * pixel_area / 10000.0)

    color = colorize_mask(pred_resized)
    buf = io.BytesIO()
    Image.fromarray(color).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    return JSONResponse({"areas_ha": areas, "mask_base64": b64})
