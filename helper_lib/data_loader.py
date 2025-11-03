import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Normalize MNIST to [-1, 1] so it matches Generator's Tanh output.
_MNIST_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

def get_data_loader(
    dataset_name: str = "MNIST",
    root: str = "./data",
    batch_size: int = 128,
    train: bool = True,
    num_workers: int = 2,
    transform=None,
    download: bool = True,
):
    """
    Create a DataLoader for a supported dataset.
    Currently supports MNIST only.
    """
    if dataset_name.upper() == "MNIST":
        transform = transform or _MNIST_TRANSFORM
        ds = datasets.MNIST(root=root, train=train, transform=transform, download=download)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    loader = DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=num_workers, drop_last=True)
    return loader

def get_mnist_loaders(
    root: str = "./data",
    batch_size: int = 128,
    num_workers: int = 2,
    download: bool = True,
    transform=None
):
    """
    Convenience function returning (train_loader, test_loader) for MNIST.
    """
    train_loader = get_data_loader("MNIST", root, batch_size, True, num_workers, transform, download)
    test_loader  = get_data_loader("MNIST", root, batch_size, False, num_workers, transform, download)
    return train_loader, test_loader
