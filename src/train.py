import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet50, vgg16

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# CIFAR-10 category names used by plots and error visualization.
# CIFAR-10 類別名稱，用於繪圖與錯誤分類可視化。
CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


@dataclass
class EpochStats:
    # Per-epoch summary for later plotting and JSON export.
    # 每個 epoch 的摘要，用於後續畫圖與匯出 JSON。
    train_loss: float
    train_acc: float
    test_loss: float
    test_acc: float


def set_seed(seed: int) -> None:
    # Make training runs as reproducible as possible.
    # 盡可能讓訓練結果可重現。
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    # Prefer GPU when available for faster training.
    # 優先使用 GPU 以加速訓練。
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_dataloaders(batch_size: int, num_workers: int) -> Tuple[DataLoader, DataLoader]:
    # pin_memory speeds up host-to-GPU transfer when CUDA is enabled.
    # 啟用 CUDA 時，pin_memory 可加速主記憶體到 GPU 的資料傳輸。
    use_pin_memory = torch.cuda.is_available()

    # Training augmentation:
    # 1) RandomCrop + padding adds translation invariance.
    # 2) RandomHorizontalFlip adds left-right invariance.
    # 3) Normalize stabilizes optimization.
    # 訓練增強：
    # 1) RandomCrop + padding 增加平移不變性
    # 2) RandomHorizontalFlip 增加左右翻轉不變性
    # 3) Normalize 讓最佳化更穩定
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )

    # Test transform keeps evaluation deterministic (no random augmentation).
    # 測試階段不使用隨機增強，確保評估可比較且穩定。
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )

    train_dataset = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=train_transform
    )
    test_dataset = datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    return train_loader, test_loader


def build_model(model_name: str, device: torch.device) -> nn.Module:
    # Build model architecture:
    # - VGG16: plain deep CNN with stacked convolutions.
    # - ResNet50: residual network with skip connections.
    # 建立模型架構：
    # - VGG16：堆疊卷積的深層 CNN
    # - ResNet50：具殘差捷徑連接的網路
    if model_name == "vgg16":
        model = vgg16(weights=None, num_classes=10)
    elif model_name == "resnet50":
        model = resnet50(weights=None, num_classes=10)
        # CIFAR-10 images are 32x32, so we replace ImageNet-style stem.
        # CIFAR-10 影像較小（32x32），因此替換 ImageNet 版的前端層。
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model.to(device)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    # Standard training mode enables dropout/batchnorm updates.
    # 訓練模式會啟用 dropout 與 batchnorm 統計更新。
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        # non_blocking=True can improve throughput with pinned memory.
        # non_blocking=True 搭配 pinned memory 可提升資料傳輸效率。
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # SGD update: forward -> loss -> backward -> step.
        # SGD 更新流程：前向 -> 計算 loss -> 反向 -> 更新參數。
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    collect_errors: bool = False,
) -> Tuple[float, float, List[Tuple[torch.Tensor, int, int]]]:
    # Evaluation mode disables training-only behaviors.
    # 評估模式關閉訓練專用行為，避免統計偏移。
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    errors: List[Tuple[torch.Tensor, int, int]] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * labels.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if collect_errors:
            # Save misclassified samples for visual diagnosis.
            # 保存錯分樣本，供後續可視化分析模型盲點。
            wrong_mask = preds != labels
            wrong_imgs = images[wrong_mask].detach().cpu()
            wrong_preds = preds[wrong_mask].detach().cpu()
            wrong_labels = labels[wrong_mask].detach().cpu()
            for img, pred, label in zip(wrong_imgs, wrong_preds, wrong_labels):
                errors.append((img, int(label.item()), int(pred.item())))

    return running_loss / total, correct / total, errors


def plot_curves(history: List[EpochStats], model_name: str, output_dir: Path) -> None:
    # Plot train/test accuracy and loss over epochs for one model.
    # 畫出單一模型的 train/test 準確率與損失曲線。
    epochs = range(1, len(history) + 1)
    train_acc = [s.train_acc for s in history]
    test_acc = [s.test_acc for s in history]
    train_loss = [s.train_loss for s in history]
    test_loss = [s.test_loss for s in history]

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_acc, label="Train Accuracy")
    plt.plot(epochs, test_acc, label="Test Accuracy")
    plt.title(f"{model_name.upper()} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_loss, label="Train Loss")
    plt.plot(epochs, test_loss, label="Test Loss")
    plt.title(f"{model_name.upper()} Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    fig_path = output_dir / "figures" / f"{model_name}_curves.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()


def denormalize(image: torch.Tensor) -> np.ndarray:
    # Revert normalization so matplotlib shows natural-looking colors.
    # 將標準化反轉，讓 matplotlib 顯示正常色彩。
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
    img = image * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return img


def plot_misclassified(
    errors: List[Tuple[torch.Tensor, int, int]], model_name: str, output_dir: Path, max_images: int = 25
) -> None:
    # Show a grid of wrong predictions: T=true class, P=predicted class.
    # 顯示錯誤預測影像網格：T=真實類別，P=預測類別。
    if not errors:
        return

    num_show = min(max_images, len(errors))
    cols = 5
    rows = int(np.ceil(num_show / cols))

    plt.figure(figsize=(12, 2.5 * rows))
    for idx in range(num_show):
        img, true_label, pred_label = errors[idx]
        plt.subplot(rows, cols, idx + 1)
        plt.imshow(denormalize(img))
        plt.title(f"T:{CLASS_NAMES[true_label]}\nP:{CLASS_NAMES[pred_label]}", fontsize=8)
        plt.axis("off")

    plt.tight_layout()
    fig_path = output_dir / "misclassified" / f"{model_name}_misclassified.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()


def run_training(
    model_name: str,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    output_dir: Path,
) -> Dict:
    # Training recipe:
    # - Loss: CrossEntropy for multi-class classification.
    # - Optimizer: SGD with momentum.
    # - LR schedule: cosine annealing across epochs.
    # 訓練設定：
    # - 損失函數：CrossEntropy（多類別分類）
    # - 最佳化器：帶 momentum 的 SGD
    # - 學習率排程：Cosine Annealing
    model = build_model(model_name, device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history: List[EpochStats] = []

    start = time.perf_counter()
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        # One complete epoch = all train batches once, then evaluate on test set.
        # 一個完整 epoch = 所有訓練批次跑完一次，接著在測試集評估。
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc, _ = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        history.append(EpochStats(train_loss, train_acc, test_loss, test_acc))
        best_acc = max(best_acc, test_acc)

        print(
            f"[{model_name}] Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}"
        )

    duration = time.perf_counter() - start
    # Final evaluation with misclassification collection for diagnostic plots.
    # 最後一次評估會收集錯誤樣本，用於診斷圖。
    final_test_loss, final_test_acc, errors = evaluate(
        model, test_loader, criterion, device, collect_errors=True
    )

    plot_curves(history, model_name, output_dir)
    plot_misclassified(errors, model_name, output_dir)

    model_path = output_dir / f"{model_name}.pt"
    torch.save(model.state_dict(), model_path)

    metrics = {
        "model": model_name,
        "epochs": epochs,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "best_test_accuracy": best_acc,
        "final_test_accuracy": final_test_acc,
        "final_test_loss": final_test_loss,
        "training_time_sec": duration,
        "history": [s.__dict__ for s in history],
    }

    metrics_path = output_dir / "metrics" / f"{model_name}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics


def parse_args() -> argparse.Namespace:
    # CLI parameters allow quick experiments without code edits.
    # 透過命令列參數可快速做實驗，不需改程式碼。
    parser = argparse.ArgumentParser(description="Train VGG16 and ResNet50 on CIFAR-10")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["vgg16", "resnet50"],
        choices=["vgg16", "resnet50"],
        help="Models to train",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # Create output folders once; repeated runs will reuse them.
    # 建立輸出資料夾；重複執行時可重用既有目錄。
    output_dir = Path(args.output_dir)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (output_dir / "misclassified").mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")

    train_loader, test_loader = get_dataloaders(args.batch_size, args.num_workers)

    # Train selected models sequentially and gather summary metrics.
    # 依序訓練使用者指定模型，並彙整指標摘要。
    summary: Dict[str, Dict] = {}
    for model_name in args.models:
        summary[model_name] = run_training(
            model_name=model_name,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            output_dir=output_dir,
        )

    summary_path = output_dir / "metrics" / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Training Summary ===")
    for model_name, metrics in summary.items():
        print(
            f"{model_name}: final_acc={metrics['final_test_accuracy']:.4f}, "
            f"best_acc={metrics['best_test_accuracy']:.4f}, "
            f"time={metrics['training_time_sec']:.1f}s"
        )


if __name__ == "__main__":
    main()
