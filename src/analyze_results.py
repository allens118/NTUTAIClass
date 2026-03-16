import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet50, vgg16

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# CIFAR-10 class names for axis labels and confusion analysis.
# CIFAR-10 類別名稱，用於座標軸標籤與混淆矩陣分析。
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


def parse_args() -> argparse.Namespace:
    # CLI options for output path and data loading speed.
    # 命令列參數：輸出路徑與資料載入速度。
    parser = argparse.ArgumentParser(description="Generate HW1 analysis plots")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def build_model(model_name: str, device: torch.device) -> nn.Module:
    # Recreate the same architecture used during training, then load saved weights.
    # 重建與訓練時一致的模型架構，再載入權重。
    if model_name == "vgg16":
        model = vgg16(weights=None, num_classes=10)
    elif model_name == "resnet50":
        model = resnet50(weights=None, num_classes=10)
        # Keep CIFAR-10 compatible stem (3x3 conv, no maxpool).
        # 使用 CIFAR-10 版本前端層（3x3 卷積，移除 maxpool）。
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return model.to(device)


def get_test_loader(batch_size: int, num_workers: int) -> DataLoader:
    # Same normalization as training/evaluation for consistency.
    # 與訓練/評估相同的正規化設定，確保一致性。
    use_pin_memory = torch.cuda.is_available()
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )


def load_summary(output_dir: Path) -> dict:
    # summary.json contains history, final accuracy, and training time.
    # summary.json 包含歷史曲線、最終準確率與訓練時間。
    return json.loads((output_dir / "metrics" / "summary.json").read_text(encoding="utf-8"))


def plot_combined_curves(summary: dict, out_dir: Path) -> None:
    # Compare train/test curves of both models in one figure.
    # 在同一張圖比較兩個模型的 train/test 曲線。
    vgg_hist = summary["vgg16"]["history"]
    res_hist = summary["resnet50"]["history"]
    epochs = np.arange(1, len(vgg_hist) + 1)

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.plot(epochs, [x["train_acc"] for x in vgg_hist], label="VGG16 Train")
    plt.plot(epochs, [x["test_acc"] for x in vgg_hist], label="VGG16 Test")
    plt.title("VGG16 Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(2, 2, 2)
    plt.plot(epochs, [x["train_acc"] for x in res_hist], label="ResNet50 Train")
    plt.plot(epochs, [x["test_acc"] for x in res_hist], label="ResNet50 Test")
    plt.title("ResNet50 Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(2, 2, 3)
    plt.plot(epochs, [x["train_loss"] for x in vgg_hist], label="VGG16 Train")
    plt.plot(epochs, [x["test_loss"] for x in vgg_hist], label="VGG16 Test")
    plt.title("VGG16 Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(2, 2, 4)
    plt.plot(epochs, [x["train_loss"] for x in res_hist], label="ResNet50 Train")
    plt.plot(epochs, [x["test_loss"] for x in res_hist], label="ResNet50 Test")
    plt.title("ResNet50 Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_dir / "combined_accuracy_loss.png", dpi=160)
    plt.close()


def plot_generalization_gap(summary: dict, out_dir: Path) -> None:
    # Generalization gap = train accuracy - test accuracy.
    # 泛化落差 = 訓練準確率 - 測試準確率。
    plt.figure(figsize=(9, 5))
    for model_name, color in [("vgg16", "tab:blue"), ("resnet50", "tab:orange")]:
        hist = summary[model_name]["history"]
        epochs = np.arange(1, len(hist) + 1)
        gap = np.array([x["train_acc"] - x["test_acc"] for x in hist])
        plt.plot(epochs, gap, marker="o", color=color, label=model_name)

    plt.title("Generalization Gap (Train Acc - Test Acc)")
    plt.xlabel("Epoch")
    plt.ylabel("Gap")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "generalization_gap.png", dpi=160)
    plt.close()


def plot_time_to_accuracy(summary: dict, out_dir: Path) -> None:
    # Estimate time-to-accuracy by distributing total time uniformly per epoch.
    # 以「每個 epoch 時間均分」估算 time-to-accuracy 曲線。
    plt.figure(figsize=(9, 5))
    for model_name, color in [("vgg16", "tab:green"), ("resnet50", "tab:red")]:
        hist = summary[model_name]["history"]
        total_time = summary[model_name]["training_time_sec"]
        epochs = len(hist)
        times = np.linspace(total_time / epochs, total_time, epochs)
        test_acc = [x["test_acc"] for x in hist]
        plt.plot(times, test_acc, marker="o", color=color, label=f"{model_name} (estimated)")

    plt.title("Time-to-Accuracy (Estimated by Uniform Epoch Time)")
    plt.xlabel("Training Time (sec)")
    plt.ylabel("Test Accuracy")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "time_to_accuracy.png", dpi=160)
    plt.close()


@torch.no_grad()
def evaluate_confusion(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    # Build confusion matrix: rows=true class, cols=predicted class.
    # 建立混淆矩陣：列為真實類別、行為預測類別。
    cm = np.zeros((10, 10), dtype=np.int64)
    model.eval()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(images)
        preds = outputs.argmax(dim=1)
        for t, p in zip(labels.cpu().numpy(), preds.cpu().numpy()):
            cm[t, p] += 1
    return cm


def plot_confusion(cm: np.ndarray, model_name: str, out_dir: Path) -> None:
    # Render confusion heatmap for one model.
    # 繪製單一模型的混淆矩陣熱圖。
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, cmap="Blues")
    plt.title(f"{model_name.upper()} Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(CLASS_NAMES))
    plt.xticks(ticks, CLASS_NAMES, rotation=45, ha="right")
    plt.yticks(ticks, CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_dir / f"{model_name}_confusion_matrix.png", dpi=160)
    plt.close()


def plot_per_class_accuracy(vgg_cm: np.ndarray, res_cm: np.ndarray, out_dir: Path) -> None:
    # Per-class accuracy = diagonal / row sum of confusion matrix.
    # 各類別準確率 = 混淆矩陣對角線 / 各列總和。
    vgg_acc = np.diag(vgg_cm) / np.maximum(vgg_cm.sum(axis=1), 1)
    res_acc = np.diag(res_cm) / np.maximum(res_cm.sum(axis=1), 1)

    x = np.arange(len(CLASS_NAMES))
    width = 0.38

    plt.figure(figsize=(11, 5))
    plt.bar(x - width / 2, vgg_acc, width=width, label="VGG16")
    plt.bar(x + width / 2, res_acc, width=width, label="ResNet50")
    plt.xticks(x, CLASS_NAMES, rotation=25, ha="right")
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("Per-class Accuracy Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "per_class_accuracy.png", dpi=160)
    plt.close()


def plot_top_misclassification(cm: np.ndarray, model_name: str, out_dir: Path, top_k: int = 10) -> None:
    # Find top-K off-diagonal confusion pairs to expose failure patterns.
    # 找出前 K 大非對角誤分類組合，觀察模型常見失敗模式。
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)

    pairs = []
    for true_idx in range(10):
        for pred_idx in range(10):
            count = int(cm_no_diag[true_idx, pred_idx])
            if count > 0:
                pairs.append((count, true_idx, pred_idx))

    pairs.sort(reverse=True)
    top_pairs = pairs[:top_k]

    labels = [f"{CLASS_NAMES[t]}->{CLASS_NAMES[p]}" for _, t, p in top_pairs]
    counts = [c for c, _, _ in top_pairs]

    plt.figure(figsize=(11, 5))
    plt.barh(labels[::-1], counts[::-1], color="tab:purple")
    plt.title(f"Top-{top_k} Misclassification Pairs ({model_name.upper()})")
    plt.xlabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / f"{model_name}_top_misclassification.png", dpi=160)
    plt.close()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    analysis_dir = output_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    # Curve-based analysis from logged training history.
    # 先以訓練紀錄產生曲線型分析圖。
    summary = load_summary(output_dir)
    plot_combined_curves(summary, analysis_dir)
    plot_generalization_gap(summary, analysis_dir)
    plot_time_to_accuracy(summary, analysis_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for analysis: {device}")
    test_loader = get_test_loader(args.batch_size, args.num_workers)

    # Model-based analysis from saved checkpoints.
    # 再從儲存的模型權重計算混淆矩陣相關分析。
    confusions = {}
    for model_name in ["vgg16", "resnet50"]:
        model = build_model(model_name, device)
        weight_path = output_dir / f"{model_name}.pt"
        state_dict = torch.load(weight_path, map_location=device)
        model.load_state_dict(state_dict)

        cm = evaluate_confusion(model, test_loader, device)
        confusions[model_name] = cm
        plot_confusion(cm, model_name, analysis_dir)
        plot_top_misclassification(cm, model_name, analysis_dir)
        print(f"Generated confusion-based plots for {model_name}")

    plot_per_class_accuracy(confusions["vgg16"], confusions["resnet50"], analysis_dir)

    print(f"Analysis images generated at: {analysis_dir}")


if __name__ == "__main__":
    main()
