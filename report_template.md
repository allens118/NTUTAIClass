# HW1A Report Template (VGG16 vs ResNet50 on CIFAR-10)

## 1. Experimental Setup

- Dataset: CIFAR-10 (50,000 train / 10,000 test, 32x32 RGB)
- Framework: PyTorch
- Models: VGG16, ResNet50
- Epochs: 10
- Batch size: 128
- Learning rate: 0.01
- Optimizer: SGD (momentum=0.9, weight_decay=5e-4)
- Device: GPU (NVIDIA GeForce RTX 2060, CUDA)

## 2. Quantitative Results

| Model | Best Test Accuracy | Final Test Accuracy | Final Test Loss | Training Time (sec) |
|---|---:|---:|---:|---:|
| VGG16 | 0.8001 | 0.8001 | 0.5748 | 555.3 |
| ResNet50 | 0.8010 | 0.8010 | 0.5939 | 1535.1 |

## 3. Training Curves

### 3.1 VGG16

![VGG16 Curves](outputs/figures/vgg16_curves.png)

### 3.2 ResNet50

![ResNet50 Curves](outputs/figures/resnet50_curves.png)

## 4. Misclassified Examples

### 4.1 VGG16

![VGG16 Misclassified](outputs/misclassified/vgg16_misclassified.png)

### 4.2 ResNet50

![ResNet50 Misclassified](outputs/misclassified/resnet50_misclassified.png)

## 5. Discussion (VGG vs ResNet)

- Accuracy comparison:
  - ResNet50 achieved a slightly higher final test accuracy than VGG16 (0.8010 vs 0.8001), but the margin was very small (+0.0009).
- Training time comparison:
  - ResNet50 required much longer training time (1535.1s) than VGG16 (555.3s), about 2.76x slower under the same setting.
- Convergence behavior (loss/accuracy curves):
  - Both models showed steady improvement across epochs. VGG16 converged smoothly and reached competitive accuracy earlier, while ResNet50 caught up gradually by later epochs.
- Typical failure cases from misclassified images:
  - Most errors occurred on visually similar classes, such as automobile vs truck and cat vs dog, especially when object scale was small or background clutter was strong.

## 6. Conclusion

- For this experiment (10 epochs on CIFAR-10), VGG16 provided better efficiency (time-to-accuracy), while ResNet50 provided only a marginal accuracy gain. If computation budget is limited, VGG16 is the more practical choice; if peak accuracy is prioritized and more training time is acceptable, ResNet50 remains a valid option.

## 7. MQTT / IoT Platform Integration (Bilingual)

### 7.1 Objective / 目的

- 中文：將訓練與分析產生的圖片（curves、misclassified、analysis、report pages）透過 MQTT 發佈到 IoT 平台，方便在 dashboard 即時查看。  
  English: Publish generated images (curves, misclassified samples, analysis plots, and report pages) to an IoT platform through MQTT for real-time dashboard viewing.

### 7.2 Publishing Method / 發佈方式

- 中文：本專案使用 `src/publish_mqtt_images.py`，會自動掃描 `outputs/` 底下所有 `.png`，依序發佈到指定 Topic。  
  English: This project uses `src/publish_mqtt_images.py`, which automatically scans all `.png` files under `outputs/` and publishes them to sequential MQTT topics.
- 中文：為避免公開敏感資訊，報告與程式碼僅保留參數化寫法，不包含實際 broker 與帳號密碼。  
  English: To avoid exposing sensitive information, this report and code keep MQTT settings parameterized and do not include real broker or account credentials.

```powershell
python src/publish_mqtt_images.py --host <MQTT_BROKER_HOST> --port <MQTT_BROKER_PORT> --topic-prefix <MQTT_TOPIC_PREFIX> --qos 1
```

### 7.3 Topic Design / Topic 設計

- 中文：第 N 張圖片會送到 `<MQTT_TOPIC_PREFIX>/image_NN`（例如 `<MQTT_TOPIC_PREFIX>/image_01`）。  
  English: The N-th image is published to `<MQTT_TOPIC_PREFIX>/image_NN` (for example, `<MQTT_TOPIC_PREFIX>/image_01`).
- 中文：可使用 `<MQTT_TOPIC_PREFIX>/<student_id>/image_NN`，避免多組資料互相覆蓋。  
  English: You can use `<MQTT_TOPIC_PREFIX>/<student_id>/image_NN` to prevent cross-team topic collisions.

### 7.4 Dashboard Verification / 平台驗證

- 中文：登入你的 IoT 平台（`<IOT_DASHBOARD_URL>`）後，訂閱對應 Topic（例如 `<MQTT_TOPIC_PREFIX>/#`）確認上傳成功。  
  English: After logging in to your IoT dashboard (`<IOT_DASHBOARD_URL>`), subscribe to the target topic (e.g., `<MQTT_TOPIC_PREFIX>/#`) to verify successful upload.
- 中文：若平台支援圖片 payload 顯示，可直接查看影像；否則可用訊息數與 payload 大小驗證。  
  English: If the platform supports image payload rendering, images can be viewed directly; otherwise, validate by message count and payload size.

### 7.5 Result Summary / 結果摘要

- 中文：本實驗完成模型結果圖的 MQTT 發佈流程，形成「模型訓練 -> 分析產圖 -> 平台展示」流程。  
  English: This experiment completes MQTT publication of model-result images and forms an end-to-end pipeline: training -> analysis visualization -> dashboard presentation.
