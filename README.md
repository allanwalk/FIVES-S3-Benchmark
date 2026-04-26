# FIVES-S3-Benchmark

S3 半監督學習 vs Benchmark 純監督在 FIVES 視網膜血管分割資料集上的實驗比較。

## 專案結構

```
FIVES-S3-Benchmark/
├── s3_semi_supervised/      # S3 半監督訓練程式碼
│   ├── train_s3_FIVES_origin_2.py   # 主訓練腳本（支援 --mode / --fix 消融）
│   ├── dataset_3channel.py          # 3-channel RGB 資料集
│   ├── soft_cldice.py               # Soft clDice 損失函數
│   └── transforms/                  # 資料增強
├── benchmark_supervised/    # Benchmark 純監督訓練程式碼
│   ├── train_baseline.py            # 主訓練腳本
│   ├── trainer.py                   # 訓練器
│   ├── config/                      # 各實驗設定檔
│   └── datasets/                    # 資料集類別
├── evaluation/              # 統一評估腳本
│   └── unified_eval.py              # 統一指標計算
├── data_splits/             # 資料切分檔案
│   ├── labeled_300.txt              # 300 張有標註（每類 75 張）
│   ├── labeled_100.txt              # 100 張有標註（每類 25 張）
│   ├── labeled_60.txt               # 60 張有標註（每類 15 張）
│   ├── labeled_40.txt               # 40 張有標註（每類 10 張）
│   ├── unlabeled_300.txt            # 300 張未標註
│   └── val_200.txt                  # 200 張驗證
└── reports/                 # 實驗報告
    ├── EXPERIMENT_SUMMARY_DATA.md   # 數據摘要
    ├── EXPERIMENT_RESULTS_S3_vs_Benchmark.md  # 完整實驗報告
    ├── WEEKLY_REPORT_0418_0422.md   # 週報
    └── EXPERIMENT_PLAN_S3_vs_Benchmark.md     # 實驗計畫
```

## 實驗結果摘要

### Benchmark 純監督（CLAHE + 512² + Soft_clDice）

| Labels | FR-UNet (7.38M) | ResNeSt101e (55.26M) |
|--------|-----------------|---------------------|
| 40     | OOM             | 0.8571              |
| 60     | 0.7772          | 0.8816              |
| 100    | 0.8536          | 0.8957              |
| 300    | 0.9043          | 0.9104              |

### S3 消融實驗（300 labels, 無 CLAHE + 1024²）

| Step | 組件     | F1     | 差距   |
|------|----------|--------|--------|
| 0    | 純監督   | 0.9079 | 基線   |
| 2    | +偽標籤  | 0.8861 | -2.2%  |
| 4    | +Student | 0.868  | -4.0%  |

### S3 修復消融（300 labels）

| Fix | 修復           | F1     |
|-----|----------------|--------|
| 1   | 延遲啟動       | 0.9060 |
| 3   | +不回傳Teacher | 0.9080 |

### S3 Fix3 少標註場景

| Labels | S3 Fix3 | 純監督 | 增益 |
|--------|---------|--------|------|
| 60     | 0.8981  | 0.8816 | +1.65% |

## 環境

- PyTorch 2.0+
- segmentation_models_pytorch
- CUDA 11.7+
- GPU: Tesla V100-DGXS-32GB
