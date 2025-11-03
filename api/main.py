# api/main.py
import io
import sys
import os
from typing import Optional

from fastapi import FastAPI, Response
from pydantic import BaseModel
from PIL import Image
import numpy as np
import torch

# --- Make sure we can import from project root ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from helper_lib.utils import set_seed, get_device
from helper_lib.data_loader import get_mnist_loaders
from helper_lib.model import get_model
from helper_lib.trainer import train_gan
from helper_lib.generator import generate_samples

app = FastAPI(title="GAN Helper API", version="0.1.0")

# --- Global state for trained models ---
STATE = {
    "models": None,
    "device": get_device()
}

# --- Request body schemas ---
class TrainRequest(BaseModel):
    epochs: int = 3
    batch_size: int = 128
    seed: int = 42

class SampleRequest(BaseModel):
    num_samples: int = 16
    z_dim: int = 100

# --- Health check ---
@app.get("/health")
def health():
    return {"status": "ok", "device": STATE["device"]}

# --- Train endpoint ---
@app.post("/train_gan")
def train_gan_endpoint(cfg: TrainRequest):
    """
    Train GAN model on MNIST dataset.
    """
    set_seed(cfg.seed)
    device = STATE["device"]
    train_loader, _ = get_mnist_loaders(batch_size=cfg.batch_size)

    models = get_model("GAN")
    models = train_gan(models, train_loader, device=device, epochs=cfg.epochs)
    STATE["models"] = models

    return {
        "status": "training complete",
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "device": device
    }

# --- Helper: build PNG grid ---
def _tensor_grid(imgs: torch.Tensor, cols: int = 8) -> Image.Image:
    """
    Convert [N,1,28,28] tensor (range [-1,1]) to a single grid PIL image.
    """
    n = imgs.shape[0]
    rows = (n + cols - 1) // cols
    imgs = (imgs.clamp(-1, 1) + 1.0) * 127.5
    imgs = imgs.byte().cpu().numpy()  # [N,1,28,28]

    grid = np.full((rows * 28, cols * 28), 255, dtype=np.uint8)
    k = 0
    for r in range(rows):
        for c in range(cols):
            if k < n:
                grid[r * 28:(r + 1) * 28, c * 28:(c + 1) * 28] = imgs[k, 0]
            k += 1
    return Image.fromarray(grid)

# --- Sample endpoint ---
@app.post(
    "/sample",
    responses={
        200: {
            "content": {"image/png": {}},
            "description": "PNG grid of generated digits",
        }
    },
)
def sample_endpoint(cfg: SampleRequest):
    """
    Generate a grid of digit samples from trained GAN.
    Returns: PNG image bytes.
    """
    if STATE["models"] is None:
        return {"error": "Model not trained yet. Call /train_gan first."}

    device = STATE["device"]
    with torch.no_grad():
        imgs = generate_samples(
            STATE["models"],
            device=device,
            num_samples=cfg.num_samples,
            z_dim=cfg.z_dim,
            show=False,
            save_path=None
        )

    img = _tensor_grid(imgs, cols=min(8, cfg.num_samples))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")
