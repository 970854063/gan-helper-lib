import torch
import torch.nn.functional as F

# =========================
# Supervised classifier training (Module 4 style)
# =========================

def train_model(model, data_loader, optimizer, device="cpu", epochs=5):
    """
    Train a classification model with CrossEntropyLoss.
    """
    model = model.to(device)
    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total = 0
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = F.cross_entropy(out, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            preds = out.argmax(dim=1)
            total_correct += (preds == y).sum().item()
            total += x.size(0)

        avg_loss = total_loss / total
        acc = total_correct / total
        print(f"[Classifier] Epoch {ep+1}/{epochs} | loss={avg_loss:.4f} | acc={acc:.4f}")
    return model

# =========================
# GAN training (Module 6)
# =========================

def train_gan(
    models,
    data_loader,
    device="cpu",
    epochs=10,
    lr=2e-4,
    betas=(0.5, 0.999),
    z_dim=100,
    d_steps=1,
    g_steps=1
):
    """
    Standard GAN training loop on MNIST using BCE loss and alternating updates.

    Args:
        models: dict with {"generator": nn.Module, "discriminator": nn.Module}
        data_loader: MNIST training loader (normalized to [-1, 1])
        device: "cpu" or "cuda"
        epochs: number of training epochs
        lr: Adam learning rate (used for both G and D)
        betas: Adam betas
        z_dim: latent noise dimension
        d_steps: discriminator updates per iteration
        g_steps: generator updates per iteration

    Returns:
        dict with trained {"generator", "discriminator"} on the provided device.
    """
    G = models["generator"].to(device)
    D = models["discriminator"].to(device)

    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=betas)
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=betas)
    bce = torch.nn.BCELoss()

    for ep in range(epochs):
        for real, _ in data_loader:
            real = real.to(device)          # [B, 1, 28, 28]
            B = real.size(0)
            real = real.view(B, -1)         # [B, 784]

            # ---- Train D ----
            for _ in range(d_steps):
                z = torch.randn(B, z_dim, device=device)
                with torch.no_grad():
                    fake = G(z)             # [B, 784]

                D_real = D(real)
                D_fake = D(fake)

                y_real = torch.ones_like(D_real)
                y_fake = torch.zeros_like(D_fake)

                loss_d_real = bce(D_real, y_real)
                loss_d_fake = bce(D_fake, y_fake)
                loss_d = (loss_d_real + loss_d_fake)

                opt_d.zero_grad()
                loss_d.backward()
                opt_d.step()

            # ---- Train G ----
            for _ in range(g_steps):
                z = torch.randn(B, z_dim, device=device)
                fake = G(z)
                D_fake = D(fake)
                y_gen = torch.ones_like(D_fake)  # Generator wants D(fake) ≈ 1
                loss_g = bce(D_fake, y_gen)

                opt_g.zero_grad()
                loss_g.backward()
                opt_g.step()

        print(f"[GAN] Epoch {ep+1}/{epochs} | loss_D={loss_d.item():.4f} | loss_G={loss_g.item():.4f}")

    return {"generator": G, "discriminator": D}
