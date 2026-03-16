# AI 2024 HW1A - CIFAR-10 Classification with VGG16 and ResNet50

本專案比較兩個經典 CNN 模型（`VGG16`、`ResNet50`）在 CIFAR-10 的表現，並輸出訓練曲線、混淆矩陣分析、誤分類案例與報告圖片。  
This project compares two classic CNN models (`VGG16`, `ResNet50`) on CIFAR-10, and exports training curves, confusion-matrix analysis, misclassified samples, and report images.

## 1. 模型架構說明 (Model Architecture)

### VGG16
- 使用 `torchvision.models.vgg16(weights=None, num_classes=10)`。 / Uses `torchvision.models.vgg16(weights=None, num_classes=10)`.
- 架構特色是深度堆疊卷積搭配全連接分類器，沒有殘差捷徑。 / The architecture stacks deep convolution blocks with a fully connected classifier, without residual shortcuts.
- 適合當作深層 CNN 基準模型，結構直觀但參數量較大。 / It is a strong deep-CNN baseline with a straightforward structure but relatively large parameter count.

### ResNet50
- 使用 `torchvision.models.resnet50(weights=None, num_classes=10)`。 / Uses `torchvision.models.resnet50(weights=None, num_classes=10)`.
- 原始 ResNet50 為 ImageNet 224x224 設計，因此本作業針對 CIFAR-10 進行調整。 / Original ResNet50 is designed for ImageNet 224x224, so this homework adjusts it for CIFAR-10.
- `conv1` 改為 `3x3, stride=1, padding=1` 以保留小圖細節。 / `conv1` is changed to `3x3, stride=1, padding=1` to preserve small-image details.
- `maxpool` 改成 `Identity()`，避免 32x32 影像過早降採樣。 / `maxpool` is replaced by `Identity()` to avoid overly aggressive early downsampling on 32x32 images.
- 殘差連接（skip connection）可減緩深層網路訓練困難。 / Residual skip connections help stabilize optimization in deep networks.

## 2. 訓練方式說明 (Training Procedure)

### Dataset 與前處理 (Dataset and Preprocessing)
- 資料集為 CIFAR-10（50,000 訓練 / 10,000 測試）。 / Dataset is CIFAR-10 (50,000 train / 10,000 test).
- 訓練增強使用 `RandomCrop(32, padding=4)` 與 `RandomHorizontalFlip()`。 / Training augmentation uses `RandomCrop(32, padding=4)` and `RandomHorizontalFlip()`.
- 標準化使用 `mean=(0.4914, 0.4822, 0.4465)`、`std=(0.2470, 0.2435, 0.2616)`。 / Normalization uses `mean=(0.4914, 0.4822, 0.4465)` and `std=(0.2470, 0.2435, 0.2616)`.

### Optimization 設定 (Optimization Setup)
- 損失函數為 `CrossEntropyLoss`。 / Loss function is `CrossEntropyLoss`.
- Optimizer 為 `SGD(lr=0.01, momentum=0.9, weight_decay=5e-4)`。 / Optimizer is `SGD(lr=0.01, momentum=0.9, weight_decay=5e-4)`.
- 學習率排程為 `CosineAnnealingLR(T_max=epochs)`。 / Learning-rate scheduler is `CosineAnnealingLR(T_max=epochs)`.
- 預設訓練參數為 `epochs=10`、`batch_size=128`、`seed=42`。 / Default training setup is `epochs=10`, `batch_size=128`, and `seed=42`.

### 輸出內容 (Outputs)
- 每個 epoch 會記錄 train/test 的 accuracy 與 loss。 / For every epoch, train/test accuracy and loss are logged.
- 訓練完成後會輸出模型權重、曲線圖、誤分類圖、分析圖與 metrics JSON。 / After training, the pipeline exports model weights, learning curves, misclassification figures, analysis plots, and metrics JSON files.

## 3. 結果說明 (Results from Current Run)

以下結果來自 `outputs/metrics/summary.json`（10 epochs）。  
The following results are from `outputs/metrics/summary.json` (10 epochs).

### VGG16
- Best Test Accuracy: `0.7999`
- Final Test Accuracy: `0.7999`
- Final Test Loss: `0.5796`
- Training Time: `539.4 sec`

### ResNet50
- Best Test Accuracy: `0.8003`
- Final Test Accuracy: `0.8003`
- Final Test Loss: `0.5925`
- Training Time: `1896.0 sec`

### 結果重點 (Key Takeaways)
- 兩者最終準確率幾乎相同，約 80%。 / Final accuracy is almost the same for both models, around 80%.
- ResNet50 準確率僅小幅領先，但訓練時間明顯較長。 / ResNet50 has only a slight accuracy advantage but requires much longer training time.
- 若重視速度與效率，本設定下 VGG16 較具性價比。 / If speed-efficiency is the priority, VGG16 is more cost-effective in this setup.
- 若追求更高上限，可延長訓練或進一步調整 ResNet50 超參數。 / If higher accuracy ceiling is required, extend training or further tune ResNet50 hyperparameters.

## 4. 環境與執行 (Setup and Run)

### 建立與啟用虛擬環境 (Create and activate virtual environment)
```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

若被 execution policy 擋住： / If blocked by execution policy:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 安裝套件 (Install dependencies)
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 訓練兩個模型 (Train both models)
```powershell
python src/train.py --models vgg16 resnet50 --epochs 10 --batch-size 128 --lr 0.01 --num-workers 0
```

### 產生分析圖 (Generate analysis plots)
```powershell
python src/analyze_results.py --output-dir outputs --batch-size 256 --num-workers 0
```

### 產生報告圖片（Markdown -> PNG）(Render report images)
```powershell
python src/render_report_images.py --input report_template.md --output-dir outputs/report_images
```

### MQTT 發佈圖片（可選）(Publish images to MQTT, optional)
```powershell
python src/publish_mqtt_images.py --host <MQTT_BROKER_HOST> --port <MQTT_BROKER_PORT> --topic-prefix <MQTT_TOPIC_PREFIX> --qos 1
```

## 5. 輸出檔案位置 (Output Files)

- `outputs/<model>.pt`
- `outputs/metrics/<model>_metrics.json`
- `outputs/metrics/summary.json`
- `outputs/figures/<model>_curves.png`
- `outputs/misclassified/<model>_misclassified.png`
- `outputs/analysis/*.png`
- `outputs/report_images/*.png`
