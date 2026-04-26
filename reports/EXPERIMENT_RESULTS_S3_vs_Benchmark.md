# S3 半監督 vs Benchmark 純監督 — 實驗結果報告

> **實驗日期**：2026-04-05 ~ 2026-04-08
> **資料集**：FIVES（視網膜血管分割）
> **驗證集**：200 張影像（val.txt），所有實驗共用
> **評估方式**：統一評估腳本（`unified_eval.py`），全域像素級指標，threshold=0.5

---

## 1. 實驗概覽

| 實驗 | 方法 | 模型 | 參數量 | 標註數量 | 未標註數量 | 前處理 | Epochs |
|------|------|------|--------|----------|-----------|--------|--------|
| A | 純監督 | FR-UNet | 7.38M | 300 | — | CLAHE + 512x512 | 70 |
| B | 純監督 | ResNeSt101e (smp.Unet) | 79.69M | 300 | — | CLAHE + 512x512 | 70 |
| C | S3 半監督 | ResNeSt101e (smp.Unet) | 55M | 300 | 300 | 無 CLAHE，1024x1024 | 72（後期崩潰） |

### 訓練設定對比

| 參數 | Exp A (FR-UNet) | Exp B (ResNeSt101e) | Exp C (S3 半監督) |
|------|-----------------|---------------------|-------------------|
| 優化器 | Adam | Adam | AdamW |
| 學習率 | 1e-4 | 1e-4 | 5e-5 |
| Weight Decay | 1e-5 | 1e-5 | 1e-2 |
| Scheduler | CosineAnnealingLR (T_max=40) | CosineAnnealingLR (T_max=40) | CosineAnnealingLR (T_max=300) |
| 監督損失 | Soft_clDice | Soft_clDice | Soft_clDice |
| 非監督損失 | — | — | BCEWithLogitsLoss |
| 資料增強 | Flip + 90 度旋轉 | Flip + 90 度旋轉 | 彈性形變 + GridDistortion + RandAugment |
| Batch Size | 4 | 4 | 2 (labeled) + 2 (unlabeled) |
| 影像解析度 | 512 x 512 | 512 x 512 | 1024 x 1024 |
| 混合精度 | 16-mixed | 16-mixed | 16-mixed |

---

## 2. 統一評估結果（全域像素級指標）

所有模型使用相同的 `unified_eval.py` 腳本，在相同的 200 張驗證影像上評估。

| 指標 | **Exp A: FR-UNet** | **Exp B: ResNeSt101e** | **Exp C: S3**（舊，計算方式不同） |
|------|-------------------|----------------------|----------------------------------|
| **F1（全域）** | **0.9043** | **0.9104** | 0.868 * |
| Dice | 0.9043 | 0.9104 | — |
| AUC | 0.9849 | 0.9806 | — |
| Sensitivity | 0.8969 | 0.8999 | 0.8628 |
| Specificity | 0.9933 | 0.9941 | 0.9918 |
| Precision | 0.9119 | 0.9211 | 0.8788 |
| IoU | 0.8253 | 0.8355 | — |
| MCC | 0.8971 | 0.9037 | — |
| **F1（逐張影像平均）** | 0.8864 | 0.8956 | 0.868 |
| F1 範圍 | [0.2077, 0.9522] | [0.3175, 0.9591] | — |

> \* Exp C 的 F1=0.868 是用不同的指標函數計算的（transUnet 的 `get_F1()`，逐張影像平均），無法與全域 F1 直接比較。需用 `unified_eval.py` 重新評估。

---

## 3. 與論文結果比對

| 模型 | 標註數量 | 論文 F1 | 我們的 F1 | 差異 |
|------|----------|---------|-----------|------|
| FR-UNet | 約 480（論文切分） | 0.9015 | — | — |
| FR-UNet | 300（我們的切分） | — | **0.9043** | 與論文差距 +0.28% |

Exp A 的結果與論文高度吻合（F1 差距僅 0.28%），驗證了我們實驗設定的正確性。
微小差異來自驗證集不同（我們 200 張 vs 論文約 120 張）。

備註：論文中 FR-UNet 效果最好的 Loss 其實是 **DiceBCE（F1=90.37）**，而非 clDice（F1=90.29）。
我們的實驗統一用 Soft_clDice，是為了與 S3 的損失函數一致。若改用 DiceBCE，Exp A/B 的 F1 可能還會更高。

---

## 4. 不同標註量的效能對比

在相同的 200 張驗證集上，測試不同標註數量下兩個模型的純監督效能。
所有實驗使用相同設定（CLAHE + 512x512 + Soft_clDice + Adam lr=1e-4 + 70 epochs）。
每個標註量均保持四類疾病均衡（各佔 25%）。

### 4.1 結果表

| 標註數量 | 每類張數 | FR-UNet (7.38M) | ResNeSt101e (79.69M) | 差距 |
|----------|---------|-----------------|---------------------|------|
| 40 | 10 | ❌ OOM（待重跑） | **0.8571** | — |
| 60 | 15 | **0.7772** | **0.8816** | +10.44% |
| 100 | 25 | **0.8536** | **0.8957** | +4.21% |
| 300 | 75 | **0.9043** | **0.9104** | +0.61% |

### 4.2 觀察

1. **ResNeSt101e 在所有標註量下都優於 FR-UNet**，且標註越少差距越大
   - 40 張時 FR-UNet OOM，ResNeSt101e 仍有 0.8571
   - 60 張時差距 10.44%，300 張時只差 0.61%
   - 大模型 + ImageNet 預訓練在少樣本場景下優勢顯著

2. **ResNeSt101e 對標註量不敏感**
   - 從 100 張到 300 張（3 倍），F1 只提升 1.47%（0.8957 → 0.9104）
   - 甚至 60 張就達到 0.8816，只比 300 張低 2.88%

3. **FR-UNet 對標註量敏感**
   - 60 張時 F1 只有 0.7772，顯著低於 100 張的 0.8536（+7.64%）
   - 小模型在少樣本下容易過擬合

4. **半監督的潛在價值**
   - 在 60-100 張標註的場景下，純監督效能下降明顯
   - 這正是半監督學習最有價值的區間——用未標註資料彌補標註不足

### 4.3 檔案路徑

| 實驗 | 訓練 Log | Best Model |
|------|---------|------------|
| FR-UNet 60 | `.../logs_expA_60.log` | `.../logs/FR_UNet_60/` |
| ResNeSt 60 | `.../logs_expB_60.log` | `.../logs/ResNeSt101e_60/` |
| FR-UNet 40 | ❌ OOM | — |
| ResNeSt 40 | `.../logs_expB_40.log` | `.../logs/Unet_ResNeSt101e_40/` |
| FR-UNet 100 | `.../logs_expA_100.log` | `.../logs/FR_UNet_100/` |
| ResNeSt 100 | `.../logs_expB_100.log` | `.../logs/ResNeSt101e_100/` |

所有路徑前綴：`~/Desktop/109368532/Benchmarking_Segmentation_Models/Retinal-Vessel-Segmentation-Benchmark-main/`

---

## 5. 關鍵發現

### 5.1 ResNeSt101e 在相同資料下優於 FR-UNet
- **F1：0.9104 vs 0.9043**（+0.61%）
- 更大的模型（79.69M vs 7.38M）搭配 ImageNet 預訓練，泛化能力更好
- Precision 更高（0.9211 vs 0.9119）、IoU 更高（0.8355 vs 0.8253）

### 5.2 S3 半監督目前落後於純監督基線
- S3 F1=0.868 vs 純監督 0.90+
- **瓶頸不是標註數量不足**（300 張純監督已能達到 0.90+）
- 瓶頸來自實作上的差異：
  - 缺少 CLAHE 前處理（血管對比度不足）
  - 解析度過高（1024x1024）導致 batch size 只能用 2（梯度不穩定）
  - 資料增強過度複雜，可能污染偽標籤品質
  - 超參數不佳（學習率過低、weight decay 過高、LR 衰減過慢）
  - 後期訓練崩潰（F1 在 epoch 22 達到 0.868 後一路跌到 0.42）

### 5.3 逐張影像 F1 比全域 F1 低約 1.5-1.8%
- FR-UNet：0.8864（逐張）vs 0.9043（全域），差 -1.79%
- ResNeSt101e：0.8956（逐張）vs 0.9104（全域），差 -1.48%
- 原因：少數困難影像的 F1 極低（最低 0.21 和 0.32），拉低逐張平均值

---

## 6. 實驗檔案路徑（遠端伺服器：s_03@140.124.71.5）

### Exp A（FR-UNet）
| 項目 | 路徑 |
|------|------|
| 訓練 Log | `~/Desktop/109368532/Benchmarking_Segmentation_Models/Retinal-Vessel-Segmentation-Benchmark-main/logs_expA_train.log` |
| 最佳模型 | `.../logs/FR_UNet_300/FIVES/Soft_clDice/best_model.pth`（75MB） |
| Checkpoints | 同上目錄，`checkpoint-epoch{5,10,...,70}.pth` |
| Config | `config/fives.yaml` |

### Exp B（ResNeSt101e）
| 項目 | 路徑 |
|------|------|
| 訓練 Log | `.../logs_expB_train.log` |
| 最佳模型 | `.../logs/ResNeSt101e_300/FIVES/Soft_clDice/best_model.pth`（762MB） |
| Checkpoints | 同上目錄，`checkpoint-epoch{5,10,...,70}.pth` |
| Config | `config/fives_Unet_ResNeSt101e.yaml` |

### Exp C（S3 半監督，舊版）
| 項目 | 路徑 |
|------|------|
| 訓練 Log | `~/Desktop/109368532/transfer/training_flow_log_0310-2.txt` |
| 最佳模型 | `~/Desktop/109368532/transfer/logs/FIVES/S3_pretrained/best_model.pth` |
| 訓練腳本 | `train_s3_FIVES_origin_2.py` |

### 資料切分
| 檔案 | 數量 | 路徑 |
|------|------|------|
| labeled.txt | 300（全部有 GT） | `~/Desktop/109368532/transfer/data/fives/labeled.txt` |
| unlabeled.txt | 300（全部無 GT） | `~/Desktop/109368532/transfer/data/fives/unlabeled.txt` |
| val.txt | 200（全部有 GT） | `~/Desktop/109368532/transfer/data/fives/val.txt` |

### 評估腳本
`~/Desktop/109368532/Benchmarking_Segmentation_Models/Retinal-Vessel-Segmentation-Benchmark-main/unified_eval.py`

---

## 7. 實驗結論檢討

### 7.1 目前可以確認的結論

在**相同 300 張標註、相同 200 張驗證**的條件下，使用可比較的逐張影像平均 F1：

| 方法 | 模型 | 標註 | 未標註 | F1（逐張平均） |
|------|------|------|--------|---------------|
| 純監督 | FR-UNet (7.38M) | 300 | — | 0.8864 |
| 純監督 | ResNeSt101e (79.69M) | 300 | — | 0.8956 |
| S3 半監督 | ResNeSt101e (55M) | 300 | 300 | 0.868 |

**結論**：當前版本的 S3 即使額外使用了 300 張未標註資料，F1 仍低於兩個純監督基線。
半監督的額外資料在目前的實作下**沒有帶來正面效益**。

### 7.2 工程設定不是瓶頸——消融實驗證實

為釐清 S3 落後是「工程設定差異」還是「半監督方法本身有害」，我們進行了消融實驗：
在 S3 的**完全相同工程設定**下（無 CLAHE、1024x1024、batch=2、AdamW lr=5e-5），
從完整 S3 逐步移除半監督組件，觀察 F1 如何變化。

### 7.3 消融實驗完整結果

| Step | Mode | 加入的組件 | Best F1 | Best Epoch | 與前一步差距 |
|------|------|-----------|---------|------------|-------------|
| 0 | `supervised` | 無（純監督） | **0.9079** | 189 | — |
| 1 | `teacher_only` | +雙模型 +unlabeled data | **0.9078** | 275 | -0.01% |
| 2 | `pseudo_fixed` | +偽標籤 +一致性損失（固定 0.01） | **0.8861** | 78 | **-2.17%** |
| 3 | `pseudo_rampup` | +Ramp-up +Adaptive threshold | **0.8777** | 34 | **-0.84%** |
| 4 | `full_s3` | +Student learning | **0.868** | 22 | **-0.97%** |

退化路徑：
```
0.9079 → 0.9078 → 0.8861 → 0.8777 → 0.868
  Step 0    Step 1    Step 2    Step 3    Step 4
            -0.0%     -2.2%     -0.8%     -1.0%
            雙模型     偽標籤     Ramp-up   Student
            無影響    ▼主因      ▼加劇      ▼雪上加霜
```

### 7.4 消融結果分析

#### 結論一：工程設定不是問題
- Step 0（純監督，S3 設定）F1=0.9079 > Exp B（CLAHE+512²）F1=0.8956
- 無 CLAHE、1024²、batch=2 這些設定**反而更好**（1024² 保留更多細微血管資訊）

#### 結論二：偽標籤是最大退化元兇（Step 2, -2.2%）
- 即使一致性權重只有 0.01（監督損失的 1%），偽標籤仍造成最大退化
- Best epoch 從 189 提前到 78，模型更快「學壞」，天花板更低
- 原因分析：
  - 訓練初期模型 F1 僅 0.30，此時生成的偽標籤幾乎全是錯誤的
  - BatchNorm 污染：labeled + unlabeled concat 一起 forward，BN 統計量被 unlabeled 和 strong augmentation 帶偏
  - 確認偏差：Teacher 生成偽標籤後，一致性損失的梯度回傳到 Teacher 自己

#### 結論三：Ramp-up + Adaptive Threshold 加劇退化（Step 3, -0.8%）
- Best epoch 從 78 再提前到 34
- Ramp-up 隨時間增大一致性權重，放大了偽標籤的負面影響
- Adaptive threshold 從 0.7 降到 0.5，讓更多低品質偽標籤被納入

#### 結論四：Student Learning 再添退化（Step 4, -1.0%）
- Student 只看偽標籤，從未接觸 GT，忠實地學到所有錯誤
- Validation 從 Teacher 切換到 Student，進一步降低指標
- 缺少 EMA 連接，Teacher-Student 各自發展，無法自我修正

#### 結論五：雙模型架構本身無害（Step 1, -0.0%）
- Step 0 和 Step 1 幾乎完全一樣（0.9079 vs 0.9078）
- 建立 Student 模型和載入 unlabeled DataLoader 不造成任何退化

### 7.5 原先假設的修正

| 原先假設 | 實際結果 |
|----------|---------|
| ❌ 缺 CLAHE 導致 S3 落後 | Step 0 無 CLAHE 就達到 0.9079 |
| ❌ 1024² + batch=2 訓練不穩定 | Step 0 用此設定穩定收斂至 240 epochs |
| ❌ 超參數（lr、wd）不佳 | Step 0 用 S3 超參數達到 0.91 |
| ✅ 偽標籤造成最大負面影響 | Step 1→2 下降 2.2%，是退化的主因 |
| ✅ Ramp-up 放大了負面影響 | Step 2→3 再降 0.8% |
| ✅ Student 雪上加霜 | Step 3→4 再降 1.0% |

---

## 8. 偽標籤問題的根因與修復方案

### 8.1 三個根本問題

#### 問題一：偽標籤啟動太早
- 從 epoch 0 就開始用偽標籤，但此時模型 F1 僅 0.30
- Step 0 顯示模型需要約 100 epochs 才穩定到 F1=0.90
- 前 100 個 epoch 生成的偽標籤幾乎全是錯誤的

#### 問題二：BatchNorm 污染
- Labeled + unlabeled 影像 concat 在一起做 forward pass
- BN 的 batch 統計量被 unlabeled 和 strong augmentation 影像帶偏
- batch=6（2+2+2），每張影像佔 16.7%，異常值影響巨大
- Running statistics 也被 unlabeled forward pass 持續更新，影響 validation

#### 問題三：確認偏差（Confirmation Bias）
- Teacher 生成偽標籤 → 一致性損失梯度回傳 Teacher → 強化錯誤 → 偽標籤品質更差
- 目前缺少 EMA 連接，Teacher-Student 無法互相修正

### 8.2 修復方案（按優先順序）

#### 修復一：延遲啟動偽標籤（優先度最高）
讓 Teacher 先做純監督學到 F1=0.90 以上，再啟動偽標籤機制。

```python
if epoch < warmup_epochs:   # warmup_epochs = 100
    # 純監督，跟 Step 0 一樣
    preds = model_t(imgs)
    loss = Soft_clDice(preds, labels)
else:
    # Teacher 穩定後才用偽標籤
    # ... pseudo label logic ...
```

#### 修復二：分開 Forward Pass，避免 BN 污染
不再 concat 所有影像，各自獨立 forward。

```python
# 修復前（BN 污染）
imgs_all = torch.cat((imgs, un_w, un_s))
preds_all = model_t(imgs_all)

# 修復後（BN 乾淨）
preds = model_t(imgs)              # labeled 獨立
with torch.no_grad():
    pred_w = model_t(un_w)         # unlabeled weak 獨立
pred_s = model_t(un_s)             # unlabeled strong 獨立
```

#### 修復三：一致性損失不回傳 Teacher
消除確認偏差，Teacher 只學監督損失。

```python
# 修復前（確認偏差）
t_loss = loss_su + cons_loss       # cons_loss 梯度回傳 Teacher

# 修復後
t_loss = loss_su                   # Teacher 只學監督
# cons_loss 只用於 Student
```

#### 修復四：提高 Threshold 且固定
只取最有信心的像素做偽標籤，不用 adaptive threshold。

```python
threshold = 0.9   # 只取最有信心的像素
# 不做 adaptive threshold 降低
```

#### 修復五：加入 EMA 更新
用 Student 的權重慢慢更新 Teacher，穩定偽標籤品質。

```python
# 每個 step 後
for t_param, s_param in zip(model_t.parameters(), model_s.parameters()):
    t_param.data = 0.999 * t_param.data + 0.001 * s_param.data
```

### 8.3 預期修復後的實驗

| 實驗 | 方法 | F1 基線 | F1 目標 |
|------|------|---------|---------|
| Step 0 | 純監督 | 0.9079 | — |
| S3 修復版 | 延遲啟動 + 分開 forward + 不回傳 Teacher | 0.9079 | **> 0.9079** |

**目標**：修復後的 S3 超越同設定的純監督（0.9079），證明半監督在正確實作下有增益。

### 消融實驗檔案路徑

| Step | 訓練 Log | Best Model |
|------|---------|------------|
| 0 | `~/Desktop/109368532/transfer/logs_step0.log` | `.../ablation_step0_supervised/best_model.pth` |
| 1 | `~/Desktop/109368532/transfer/logs_step1.log` | `.../ablation_step1_teacher_only/best_model.pth` |
| 2 | `~/Desktop/109368532/transfer/logs_step2.log` | `.../ablation_step2_pseudo_fixed/best_model.pth` |
| 3 | `~/Desktop/109368532/transfer/logs_step3.log` | `.../ablation_step3_pseudo_rampup/best_model.pth` |
| 4 | `~/Desktop/109368532/transfer/training_flow_log_0310-2.txt` | `.../S3_pretrained/best_model.pth` |

所有 best model 位於 `~/Desktop/109368532/transfer/logs/FIVES/` 下。
