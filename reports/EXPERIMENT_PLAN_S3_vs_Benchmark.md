# S3 半監督 vs Benchmark 比較實驗計畫

## 1. 計畫目標

證明 S3 半監督方法僅使用 300 張標註影像，即可逼近 Benchmark 純監督 FR-UNet
（480 張標註，F1=0.9015）的效能。

目前 S3 最佳 F1 = 0.868，目標提升至 F1 >= 0.90。

---

## 2. 背景

### 2.1 Benchmark 設定（FR-UNet，論文結果）
- 模型：FR-UNet（約 2M 參數），純監督
- 資料：FIVES 訓練集，約 480 張有標註 / 約 120 張驗證（seed=23，80/20 切分）
- 前處理：**CLAHE**（LAB L 通道，clipLimit=1.5，tileGrid=8x8）+ resize 512x512（INTER_NEAREST）
- 資料增強：僅 flip + 90 度旋轉
- 損失函數：Soft_clDice（alpha=0.5，iter=5）
- 優化器：Adam（lr=1e-4，wd=1e-5），CosineAnnealingLR（T_max=40）
- 訓練：70 epochs，batch_size=4，threshold=0.5
- F1 指標：逐 batch 全域像素計算，再跨 batch 平均
- 結果：**F1 = 0.9015**
- 來源：`Retinal-Vessel-Segmentation-Benchmark-main/config/fives.yaml`

### 2.2 目前 S3 設定
- 模型：smp.Unet + ResNeSt101e（55M 參數），半監督 Teacher-Student
- 資料：300 labeled + 300 unlabeled + 200 val
- 前處理：無 CLAHE，resize 1024x1024（BICUBIC）
- 資料增強：ElasticTransform + GridDistortion + Gamma + RandAugment（複雜）
- 損失函數：Soft_clDice（監督）+ BCE（非監督偽標籤）
- 優化器：AdamW（lr=5e-5，wd=1e-2），CosineAnnealingLR（T_max=300）
- 訓練：設定 1000 epochs（實際在 epoch 72 崩潰）
- F1 指標：逐張影像計算後平均
- 結果：**F1 = 0.868**（最佳在 epoch 22）

---

## 3. 需要對齊的關鍵差異

### 3.1 CLAHE 前處理（最重要）
Benchmark 使用 CLAHE 增強血管與背景對比度，我們的流程完全沒有。
這是影響最大、也最容易補上的差異。

### 3.2 解析度與 Batch Size 的取捨
1024x1024 迫使 batch_size=2（梯度不穩定）。
Benchmark 使用 512x512 + batch=4（更穩定）。

### 3.3 資料增強過度複雜
Benchmark 僅用最簡單的 flip + rotation 就達到 0.9015。
我們的設定用了大量增強，可能在半監督學習中污染偽標籤品質。

### 3.4 超參數不匹配
學習率低 5 倍、weight_decay 高 1000 倍、T_max 長 7.5 倍。

### 3.5 F1 指標計算方式不同
我們的 S3：逐張影像 F1 再平均（val batch_size=1）。
Benchmark：逐 batch 全域 F1 再平均（val batch_size=4，drop_last=True）。
影響通常不大（<1%），但最終比較時需統一。

### 3.6 驗證集不一致
目前 val.txt（99 張）與 benchmark 的切分（約 120 張，seed=23）不同。
必須使用相同的驗證集才能公平比較。

---

## 4. 實驗設計（3 組 + 1 組可選）

### 實驗 A：Benchmark 對照（已有結果）
- 方法：FR-UNet，純監督
- 資料：約 480 張有標註，約 120 張驗證
- 結果：F1 = 0.9015（論文數據）
- 用途：效能上限參考

### 實驗 B：純監督基線（需要跑）
- 方法：純監督（同 S3 使用的模型架構）
- 模型：smp.Unet + ResNeSt101e
- 資料：300 張有標註，約 120 張驗證（與 benchmark 相同）
- 預期 F1：約 0.83-0.85
- 用途：展示「300 張標註 + 純監督」的效能下限

### 實驗 C：S3 半監督（需要跑）
- 方法：S3 Teacher-Student 半監督
- 模型：smp.Unet + ResNeSt101e
- 資料：300 張有標註 + 約 380 張未標註，約 120 張驗證
- 目標 F1：**>= 0.90**
- 用途：展示半監督帶來的增益（B → C 的提升）

### 實驗 D（可選）：FR-UNet + S3 半監督
- 方法：S3 半監督，但改用 FR-UNet 作為 backbone
- 資料：同實驗 C
- 用途：排除模型架構變數，與實驗 A 直接比較

### 論文結果表（預期）

| 實驗 | 方法 | 模型 | 標註數量 | 未標註數量 | F1 |
|------|------|------|----------|-----------|-----|
| A | 純監督（論文） | FR-UNet | 480 | — | 0.9015 |
| B | 純監督（我們） | ResNeSt101e | 300 | — | 約 0.83-0.85 |
| C | **S3 半監督** | ResNeSt101e | 300 | 380 | **目標 >= 0.90** |
| D | S3 半監督 | FR-UNet | 300 | 380 | 可選 |

**論文敘事**：B→C 展示半監督增益；C 約等於 A 展示僅用 62.5% 標註即可達到全量標註的效果。

---

## 5. 實作步驟

### Step 0：產生資料切分（在遠端伺服器執行）
在 SSH 環境執行 `generate_splits.py`，產生與 benchmark 一致的 val set（seed=23，20%）。
腳本見附錄 A。

### Step 1：加入 CLAHE 前處理
**檔案**：`dataset_3channel.py`
- 新增 `apply_clahe()` 函數（LAB L 通道，clipLimit=1.5，tileGrid=8x8）
- 在 `default_loader()` 中於 `Image.open().convert('RGB')` 之後呼叫
- 參考：`dual_nnunet_project/Dataset304_FIVES/imagesTr/data_prehandle.py`

### Step 2：降低解析度至 512x512
**檔案**：`train_s3_FIVES_origin_2.py`
- `--size` 預設值：(1024,1024) → (512,512)
- `--batch_size`：2 → 4
- `--batch_size_u`：2 → 4

### Step 3：簡化資料增強
**檔案**：`transforms/aug_ablu.py`
- 新增 `get_train_simple_fives()`，僅包含 flip + RandomRotate90

**檔案**：`train_s3_FIVES_origin_2.py`
- 將 `get_train_augmentation()` 替換為 `get_train_simple_fives()`
- 強增強保持 `RandAugment_rgb_preserving(n=1, m=20)` 不變

### Step 4：調整超參數
**檔案**：`train_s3_FIVES_origin_2.py`

| 參數 | 目前值 | 改為 | 原因 |
|------|--------|------|------|
| lr | 5e-5 | 1e-4 | 對齊 benchmark |
| weight_decay | 1e-2 | 1e-5 | 對齊 benchmark |
| T_max | 300 | 40 | 加速學習率衰減 |
| Epochs | 1000 | 200 | 搭配 early stopping |
| patience | 50 | 30 | 防止後期崩潰 |

### Step 5（備選）：換用 FR-UNet
**檔案**：`networks/frunet.py`
- 將 `num_channels=1` 改為 `3`（支援 RGB 輸入）
- 將 `feature_scale=2` 改為 `1`（filter 大小：[16,32,64,128,256]）

---

## 6. 執行順序

1. 在遠端執行 `generate_splits.py`，產生 val / labeled / unlabeled txt
2. 修改 `dataset_3channel.py`（加入 CLAHE）
3. 修改 `transforms/aug_ablu.py`（新增簡化增強函數）
4. 修改 `train_s3_FIVES_origin_2.py`（解析度、batch、超參數、增強方式）
5. 執行**實驗 C**（S3 半監督，含改進）
6. 執行**實驗 B**（純監督基線，使用相同 CLAHE 與 val set）
7. 用 benchmark 的 `get_metrics()` 函數重新計算最終 F1（確保指標定義一致）
8. 整理結果表

---

## 7. 驗證清單

- [ ] val.txt 與 benchmark 的 val indices 一致（seed=23，20%）
- [ ] CLAHE 已套用（檢查第一個 epoch log 的 RGB 均值變化）
- [ ] 輸入 shape 為 (B, 3, 512, 512)，batch_size=4
- [ ] F1 在約 70 個 epoch 內收斂，無後期崩潰
- [ ] 最終 F1 使用 benchmark 的 `get_metrics()` 重新計算
- [ ] 實驗 B 的 F1 < 實驗 C 的 F1（半監督優於純監督）

---

## 附錄 A：資料切分腳本

```python
# generate_splits.py
# Run on remote server (SSH s_03@140.124.71.5)
import numpy as np
from glob import glob
import os

# ===== MODIFY THESE PATHS =====
fives_root = "/home/sdb_data/nnUNet-exp/109368532/FIVES_Dataset_Origin/train_3channel"
output_dir = "./data/fives"
num_labeled = 300

# Step 1: Reproduce benchmark val split (seed=23, 20%)
images = sorted(glob(os.path.join(fives_root, "Original", "*")))[:-1]
filenames = [os.path.basename(f) for f in images]
dataset_size = len(filenames)
print(f"Total images (after [:-1]): {dataset_size}")

indices = list(range(dataset_size))
split = int(np.floor(0.2 * dataset_size))
np.random.seed(23)
np.random.shuffle(indices)
val_indices = indices[:split]
train_indices = indices[split:]

val_files = [filenames[i] for i in sorted(val_indices)]
train_files = [filenames[i] for i in sorted(train_indices)]
print(f"Val: {len(val_files)}, Train pool: {len(train_files)}")

# Step 2: Split train pool into labeled / unlabeled
np.random.seed(42)
shuffled_train = train_files.copy()
np.random.shuffle(shuffled_train)
labeled_files = sorted(shuffled_train[:num_labeled])
unlabeled_from_labeled_pool = sorted(shuffled_train[num_labeled:])
print(f"Labeled: {len(labeled_files)}, Unlabeled (from train): {len(unlabeled_from_labeled_pool)}")

# Step 3: Write txt files
os.makedirs(output_dir, exist_ok=True)
for name, files in [("val.txt", val_files),
                     ("labeled.txt", labeled_files),
                     ("unlabeled.txt", unlabeled_from_labeled_pool)]:
    with open(os.path.join(output_dir, name), "w") as f:
        f.write("\n".join(files))
    print(f"  {name}: {len(files)} files")

print(f"\nVal first 5 indices: {sorted(val_indices)[:5]}")
print(f"Val first 5 files: {val_files[:5]}")
```

---

## 附錄 B：需要修改的檔案總覽

| 檔案 | 改動內容 |
|------|---------|
| `dataset_3channel.py` | 新增 `apply_clahe()`，修改 `default_loader()` |
| `train_s3_FIVES_origin_2.py` | size→512, batch→4, lr→1e-4, wd→1e-5, T_max→40, patience→30, 簡化增強 |
| `transforms/aug_ablu.py` | 新增 `get_train_simple_fives()` |
| `data/fives/*.txt` | 用 `generate_splits.py` 重新產生 |
