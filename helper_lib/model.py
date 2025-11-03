import torch
import torch.nn as nn

# =========================
# Classifiers (Module 4)
# =========================

class FCNN(nn.Module):
    """Simple fully connected classifier for MNIST."""
    def __init__(self, in_dim=28*28, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        return self.net(x)

class SimpleCNN(nn.Module):
    """Lightweight CNN classifier for MNIST."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

class EnhancedCNN(nn.Module):
    """CNN with BatchNorm + Dropout."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

# =========================
# GAN (Module 6)
# =========================

class MNISTGenerator(nn.Module):
    """MLP Generator: z(100) -> 28*28 image (Tanh)."""
    def __init__(self, z_dim=100, img_dim=28*28):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 256), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 512), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 1024), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, img_dim), nn.Tanh()
        )
    def forward(self, z):
        return self.net(z)

class MNISTDiscriminator(nn.Module):
    """MLP Discriminator: 28*28 image -> prob (Sigmoid)."""
    def __init__(self, img_dim=28*28):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(img_dim, 512), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1), nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

def get_model(model_name: str):
    """
    Factory. Options: 'FCNN' | 'CNN' | 'ENHANCEDCNN' | 'GAN'
    """
    name = model_name.upper()
    if name == "FCNN":
        return FCNN()
    if name == "CNN":
        return SimpleCNN()
    if name == "ENHANCEDCNN":
        return EnhancedCNN()
    if name == "GAN":
        G = MNISTGenerator()
        D = MNISTDiscriminator()
        return {"generator": G, "discriminator": D}
    raise ValueError(f"Unknown model_name: {model_name}")
