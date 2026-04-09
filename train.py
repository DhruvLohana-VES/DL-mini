import argparse
import os

import torch
import torch.nn as nn

from models.capsnet import CapsNet, MarginLoss
from models.cnn import FaceCNN
from utils import (
    ensure_dir,
    get_device,
    get_lfw_dataloaders,
    plot_history,
    save_json,
    set_seed,
    train_one_epoch,
    validate_one_epoch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Face Recognition using CNN and Capsule Networks on LFW"
    )
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./artifacts")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument(
        "--model",
        type=str,
        default="both",
        choices=["cnn", "capsnet", "both"],
        help="Which model to train.",
    )
    parser.add_argument(
        "--augment-capsnet",
        action="store_true",
        help="Apply rotation/affine augmentation when training CapsNet.",
    )
    return parser.parse_args()


def train_model(
    model_name: str,
    model: torch.nn.Module,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device,
    epochs: int,
    class_names: list[str],
    output_dir: str,
    is_capsnet: bool = False,
) -> dict[str, list[float]]:
    best_acc = 0.0
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    ckpt_dir = os.path.join(output_dir, "checkpoints")
    ensure_dir(ckpt_dir)
    ckpt_path = os.path.join(ckpt_dir, f"{model_name}_best.pt")

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            is_capsnet=is_capsnet,
        )
        val_metrics = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            is_capsnet=is_capsnet,
        )

        history["train_loss"].append(train_metrics.loss)
        history["val_loss"].append(val_metrics.loss)
        history["train_acc"].append(train_metrics.accuracy)
        history["val_acc"].append(val_metrics.accuracy)

        print(
            f"[{model_name}] Epoch {epoch:02d}/{epochs} "
            f"| train_loss={train_metrics.loss:.4f} "
            f"train_acc={train_metrics.accuracy:.4f} "
            f"| val_loss={val_metrics.loss:.4f} "
            f"val_acc={val_metrics.accuracy:.4f}"
        )

        if val_metrics.accuracy > best_acc:
            best_acc = val_metrics.accuracy
            torch.save(
                {
                    "model_type": model_name,
                    "model_state": model.state_dict(),
                    "class_names": class_names,
                    "val_acc": best_acc,
                    "history": history,
                },
                ckpt_path,
            )

    print(f"[{model_name}] Best val accuracy: {best_acc:.4f}")
    return history


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    ensure_dir(args.output_dir)
    device = get_device(prefer_cuda=True)
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_loader, val_loader, class_names = get_lfw_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        num_workers=args.num_workers,
        augment=False,
        seed=args.seed,
    )

    caps_train_loader = train_loader
    if args.augment_capsnet and args.model in {"capsnet", "both"}:
        caps_train_loader, _, _ = get_lfw_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            val_ratio=args.val_ratio,
            num_workers=args.num_workers,
            augment=True,
            seed=args.seed,
        )
        print("CapsNet augmentation enabled: rotation + mild affine distortion")

    num_classes = len(class_names)
    print(f"Number of identities/classes: {num_classes}")

    histories: dict[str, dict[str, list[float]]] = {}

    if args.model in {"cnn", "both"}:
        cnn_model = FaceCNN(num_classes=num_classes).to(device)
        cnn_optimizer = torch.optim.Adam(cnn_model.parameters(), lr=args.lr)
        cnn_criterion = nn.CrossEntropyLoss()
        histories["cnn"] = train_model(
            model_name="cnn",
            model=cnn_model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=cnn_criterion,
            optimizer=cnn_optimizer,
            device=device,
            epochs=args.epochs,
            class_names=class_names,
            output_dir=args.output_dir,
            is_capsnet=False,
        )

    if args.model in {"capsnet", "both"}:
        caps_model = CapsNet(num_classes=num_classes, routing_iters=3).to(device)
        caps_optimizer = torch.optim.Adam(caps_model.parameters(), lr=args.lr)
        caps_criterion = MarginLoss()
        histories["capsnet"] = train_model(
            model_name="capsnet",
            model=caps_model,
            train_loader=caps_train_loader,
            val_loader=val_loader,
            criterion=caps_criterion,
            optimizer=caps_optimizer,
            device=device,
            epochs=args.epochs,
            class_names=class_names,
            output_dir=args.output_dir,
            is_capsnet=True,
        )

    if histories:
        plot_path = os.path.join(args.output_dir, "accuracy_curves.png")
        json_path = os.path.join(args.output_dir, "histories.json")
        plot_history(histories, plot_path)
        save_json(json_path, histories)
        print(f"Saved training curves: {plot_path}")
        print(f"Saved metric history: {json_path}")


if __name__ == "__main__":
    main()