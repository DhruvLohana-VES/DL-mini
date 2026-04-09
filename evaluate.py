import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from models.capsnet import CapsNet, MarginLoss
from models.cnn import FaceCNN
from utils import (
    ensure_dir,
    get_device,
    get_lfw_dataloaders,
    plot_sample_predictions,
    save_confusion_matrix,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CNN and CapsNet on LFW")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./artifacts/eval")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show-samples", type=int, default=12)
    parser.add_argument("--cnn-checkpoint", type=str, default="./artifacts/checkpoints/cnn_best.pt")
    parser.add_argument(
        "--caps-checkpoint", type=str, default="./artifacts/checkpoints/capsnet_best.pt"
    )
    return parser.parse_args()


@torch.no_grad()
def evaluate_model(model, loader, criterion, device, is_capsnet: bool = False):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    y_true = []
    y_pred = []
    sample_images = None
    sample_targets = None
    sample_preds = None

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if is_capsnet:
            logits, face_caps = model(images)
            loss = criterion(logits, targets)
        else:
            logits = model(images)
            face_caps = None
            loss = criterion(logits, targets)

        preds = logits.argmax(dim=1)

        total_loss += loss.item() * images.size(0)
        total_correct += (preds == targets).sum().item()
        total_count += images.size(0)

        y_true.append(targets.cpu().numpy())
        y_pred.append(preds.cpu().numpy())

        if sample_images is None:
            sample_images = images.detach().cpu()
            sample_targets = targets.detach().cpu()
            sample_preds = preds.detach().cpu()

    return {
        "loss": total_loss / max(1, total_count),
        "accuracy": total_correct / max(1, total_count),
        "y_true": np.concatenate(y_true),
        "y_pred": np.concatenate(y_pred),
        "sample_images": sample_images,
        "sample_targets": sample_targets,
        "sample_preds": sample_preds,
        "capsules": face_caps.detach().cpu() if is_capsnet and face_caps is not None else None,
    }


def load_cnn(checkpoint_path: str, num_classes: int, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = FaceCNN(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model, checkpoint


def load_capsnet(checkpoint_path: str, num_classes: int, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = CapsNet(num_classes=num_classes, routing_iters=3).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model, checkpoint


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    device = get_device(prefer_cuda=True)
    print(f"Using device: {device}")

    _, val_loader, class_names = get_lfw_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        num_workers=args.num_workers,
        augment=False,
        seed=args.seed,
    )
    num_classes = len(class_names)

    results = {}

    if os.path.exists(args.cnn_checkpoint):
        cnn_model, _ = load_cnn(args.cnn_checkpoint, num_classes=num_classes, device=device)
        cnn_metrics = evaluate_model(
            model=cnn_model,
            loader=val_loader,
            criterion=nn.CrossEntropyLoss(),
            device=device,
            is_capsnet=False,
        )
        results["cnn"] = cnn_metrics
        print(f"CNN -> val_loss: {cnn_metrics['loss']:.4f}, val_acc: {cnn_metrics['accuracy']:.4f}")

        save_confusion_matrix(
            cnn_metrics["y_true"],
            cnn_metrics["y_pred"],
            class_names,
            os.path.join(args.output_dir, "cnn_confusion_matrix.png"),
            normalize=True,
        )
        plot_sample_predictions(
            cnn_metrics["sample_images"][: args.show_samples],
            cnn_metrics["sample_targets"][: args.show_samples],
            cnn_metrics["sample_preds"][: args.show_samples],
            class_names,
            os.path.join(args.output_dir, "cnn_sample_predictions.png"),
            max_samples=args.show_samples,
        )
    else:
        print(f"CNN checkpoint not found: {args.cnn_checkpoint}")

    if os.path.exists(args.caps_checkpoint):
        caps_model, _ = load_capsnet(args.caps_checkpoint, num_classes=num_classes, device=device)
        caps_metrics = evaluate_model(
            model=caps_model,
            loader=val_loader,
            criterion=MarginLoss(),
            device=device,
            is_capsnet=True,
        )
        results["capsnet"] = caps_metrics
        print(
            f"CapsNet -> val_loss: {caps_metrics['loss']:.4f}, val_acc: {caps_metrics['accuracy']:.4f}"
        )

        save_confusion_matrix(
            caps_metrics["y_true"],
            caps_metrics["y_pred"],
            class_names,
            os.path.join(args.output_dir, "capsnet_confusion_matrix.png"),
            normalize=True,
        )
        plot_sample_predictions(
            caps_metrics["sample_images"][: args.show_samples],
            caps_metrics["sample_targets"][: args.show_samples],
            caps_metrics["sample_preds"][: args.show_samples],
            class_names,
            os.path.join(args.output_dir, "capsnet_sample_predictions.png"),
            max_samples=args.show_samples,
        )

        if caps_metrics["capsules"] is not None:
            capsule_norms = torch.linalg.norm(caps_metrics["capsules"], dim=-1).numpy()
            np.save(os.path.join(args.output_dir, "capsule_output_norms.npy"), capsule_norms)
            print("Saved capsule output norms for optional visualization.")
    else:
        print(f"CapsNet checkpoint not found: {args.caps_checkpoint}")

    if "cnn" in results and "capsnet" in results:
        print("\nAccuracy comparison")
        print(f"CNN    : {results['cnn']['accuracy']:.4f}")
        print(f"CapsNet: {results['capsnet']['accuracy']:.4f}")


if __name__ == "__main__":
    main()