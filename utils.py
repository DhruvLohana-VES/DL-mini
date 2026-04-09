import json
import os
import random
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import LFWPeople


@dataclass
class EpochMetrics:
    loss: float
    accuracy: float


class TransformSubset(Dataset):
    """Dataset wrapper to apply custom transforms per subset index list."""

    def __init__(
        self,
        base_dataset: Dataset,
        indices: list[int],
        transform=None,
        label_map: dict[int, int] | None = None,
    ) -> None:
        self.base_dataset = base_dataset
        self.indices = indices
        self.transform = transform
        self.label_map = label_map or {}

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        image, label = self.base_dataset[self.indices[idx]]
        if self.label_map:
            label = self.label_map[int(label)]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class NumpyFacesDataset(Dataset):
    """Face dataset backed by numpy arrays (used for sklearn LFW fallback)."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None) -> None:
        self.images = images
        self.labels = labels.astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        image = self.images[idx]
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(image)
        label = int(self.labels[idx])
        if self.transform is not None:
            pil_img = self.transform(pil_img)
        return pil_img, label


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _stratified_indices(labels: np.ndarray, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []

    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0]
        rng.shuffle(cls_idx)
        n_val = max(1, int(len(cls_idx) * val_ratio))
        val_indices.extend(cls_idx[:n_val].tolist())
        train_indices.extend(cls_idx[n_val:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def get_lfw_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    val_ratio: float = 0.2,
    num_workers: int = 4,
    augment: bool = False,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, list[str]]:
    """
    Loads LFW with identities having >=20 images, then creates stratified train/val loaders.
    """
    use_sklearn_fallback = False
    try:
        base_dataset = LFWPeople(
            root=data_dir,
            split="10fold",
            image_set="funneled",
            download=True,
        )

        labels = np.array(base_dataset.targets)
        unique_labels, counts = np.unique(labels, return_counts=True)
        valid_original_labels = unique_labels[counts >= 20]
        valid_label_set = set(valid_original_labels.tolist())

        filtered_indices = [i for i, lbl in enumerate(labels.tolist()) if lbl in valid_label_set]
        filtered_labels = labels[filtered_indices]

        label_map = {int(old): new for new, old in enumerate(valid_original_labels.tolist())}
        remapped_labels = np.array([label_map[int(lbl)] for lbl in filtered_labels], dtype=np.int64)

        local_train_idx, local_val_idx = _stratified_indices(
            remapped_labels,
            val_ratio=val_ratio,
            seed=seed,
        )
        train_idx = [filtered_indices[i] for i in local_train_idx]
        val_idx = [filtered_indices[i] for i in local_val_idx]
        class_names = [base_dataset.classes[int(lbl)] for lbl in valid_original_labels.tolist()]
    except Exception:
        use_sklearn_fallback = True

    normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    train_transforms = [transforms.Resize((64, 64))]
    if augment:
        train_transforms.extend(
            [
                transforms.RandomRotation(degrees=15),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.05, 0.05),
                    scale=(0.95, 1.05),
                    shear=5,
                ),
            ]
        )
    train_transforms.extend([transforms.ToTensor(), normalize])

    train_transform = transforms.Compose(train_transforms)
    val_transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    if not use_sklearn_fallback:
        train_dataset = TransformSubset(
            base_dataset,
            train_idx,
            transform=train_transform,
            label_map=label_map,
        )
        val_dataset = TransformSubset(
            base_dataset,
            val_idx,
            transform=val_transform,
            label_map=label_map,
        )
    else:
        from sklearn.datasets import fetch_lfw_people

        lfw = fetch_lfw_people(
            data_home=data_dir,
            min_faces_per_person=20,
            resize=1.0,
            color=True,
            download_if_missing=True,
        )
        images = lfw.images
        labels = lfw.target.astype(np.int64)
        class_names = [str(name) for name in lfw.target_names]

        train_idx, val_idx = _stratified_indices(labels, val_ratio=val_ratio, seed=seed)
        train_dataset = NumpyFacesDataset(images[train_idx], labels[train_idx], transform=train_transform)
        val_dataset = NumpyFacesDataset(images[val_idx], labels[val_idx], transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )

    return train_loader, val_loader, class_names


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    correct = (preds == targets).sum().item()
    return correct / targets.size(0)


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    is_capsnet: bool = False,
) -> EpochMetrics:
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if is_capsnet:
            logits, _ = model(images)
            loss = criterion(logits, targets)
        else:
            logits = model(images)
            loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        running_correct += (preds == targets).sum().item()
        running_total += images.size(0)

    return EpochMetrics(
        loss=running_loss / max(1, running_total),
        accuracy=running_correct / max(1, running_total),
    )


@torch.no_grad()
def validate_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    is_capsnet: bool = False,
) -> EpochMetrics:
    model.eval()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if is_capsnet:
            logits, _ = model(images)
            loss = criterion(logits, targets)
        else:
            logits = model(images)
            loss = criterion(logits, targets)

        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        running_correct += (preds == targets).sum().item()
        running_total += images.size(0)

    return EpochMetrics(
        loss=running_loss / max(1, running_total),
        accuracy=running_correct / max(1, running_total),
    )


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(path: str, payload: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def plot_history(histories: dict[str, dict[str, list[float]]], out_path: str) -> None:
    plt.figure(figsize=(10, 6))
    for model_name, history in histories.items():
        plt.plot(history["train_acc"], label=f"{model_name} train")
        plt.plot(history["val_acc"], linestyle="--", label=f"{model_name} val")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    out_path: str,
    normalize: bool = True,
) -> None:
    n_classes = len(class_names)
    cm = np.zeros((n_classes, n_classes), dtype=np.float32)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)

    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar(fraction=0.046, pad=0.04)
    ticks = np.arange(n_classes)
    plt.xticks(ticks, class_names, rotation=90, fontsize=7)
    plt.yticks(ticks, class_names, fontsize=7)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()


def denormalize_batch(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([0.5, 0.5, 0.5], device=images.device).view(1, 3, 1, 1)
    std = torch.tensor([0.5, 0.5, 0.5], device=images.device).view(1, 3, 1, 1)
    return torch.clamp(images * std + mean, 0.0, 1.0)


def plot_sample_predictions(
    images: torch.Tensor,
    true_labels: torch.Tensor,
    pred_labels: torch.Tensor,
    class_names: list[str],
    out_path: str,
    max_samples: int = 12,
) -> None:
    images = denormalize_batch(images.cpu())
    true_labels = true_labels.cpu().numpy()
    pred_labels = pred_labels.cpu().numpy()

    n = min(max_samples, images.size(0))
    cols = 4
    rows = int(np.ceil(n / cols))
    plt.figure(figsize=(4 * cols, 3 * rows))
    for i in range(n):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(np.transpose(images[i].numpy(), (1, 2, 0)))
        true_name = class_names[int(true_labels[i])]
        pred_name = class_names[int(pred_labels[i])]
        color = "green" if true_labels[i] == pred_labels[i] else "red"
        plt.title(f"T: {true_name}\nP: {pred_name}", color=color, fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()