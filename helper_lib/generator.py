import torch
import numpy as np
import matplotlib.pyplot as plt

@torch.no_grad()
def generate_samples(models, device="cpu", num_samples=16, z_dim=100, show=True, save_path=None):
    """
    Sample images from a trained generator and display/save them as a grid.

    Args:
        models: dict with key "generator"
        device: device to run sampling
        num_samples: number of images to generate
        z_dim: latent dimension
        show: whether to call plt.show()
        save_path: optional path to save the figure

    Returns:
        Tensor of generated images [num_samples, 1, 28, 28] on CPU.
    """
    G = models["generator"].to(device)
    G.eval()

    z = torch.randn(num_samples, z_dim, device=device)
    imgs = G(z).view(num_samples, 1, 28, 28).cpu()

    cols = min(8, num_samples)
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols, rows))

    # ensure 2D array-like axes for unified indexing
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = np.array([axes])
    elif cols == 1:
        axes = np.array([[ax] for ax in axes])

    idx = 0
    for r in range(rows):
        for c in range(cols):
            ax = axes[r][c]
            if idx < num_samples:
                ax.imshow(imgs[idx].squeeze(), cmap="gray", vmin=-1, vmax=1)
            ax.axis("off")
            idx += 1

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    if show:
        plt.show()
    plt.close(fig)

    return imgs
