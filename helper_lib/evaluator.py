import torch
import torch.nn.functional as F

@torch.no_grad()
def evaluate_model(model, data_loader, device="cpu"):
    """
    Evaluate a classification model (average loss and accuracy).
    """
    model = model.to(device)
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    for x, y in data_loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = F.cross_entropy(out, y)
        total_loss += loss.item() * x.size(0)
        total_correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, total_correct / total
