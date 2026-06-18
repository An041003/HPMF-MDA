# HPMF-MDA Base Full Project Package

Gói này chứa mã nguồn, dữ liệu và mô hình HPMF-MDA base để chạy lại toàn bộ
pipeline chính bằng một lệnh trên Windows.

## Chạy nhanh

Mở Command Prompt hoặc PowerShell tại thư mục này và chạy:

```bat
run_full_base.bat
```

File `.bat` sẽ tự:

1. Tạo môi trường ảo `.venv`.
2. Cài các thư viện trong `requirements.txt`.
3. Chạy `PCACFMDA-no-leak`.
4. Chạy các ablation của HPMF-MDA base.
5. Xuất bảng so sánh và báo cáo tổng hợp.

## Kết quả sau khi chạy

Các file quan trọng sẽ nằm trong:

```text
outputs/summary/FULL_BASE_RUN_REPORT.md
outputs/summary/full_base_comparison.csv
outputs/summary/hard_case_comparison.csv
outputs/summary/confusion_matrix_comparison.csv
```

Kết quả chi tiết từng pipeline:

```text
outputs/pcacfmda_fair_protocol/metrics/
outputs/pcacfmda_data/metrics/
outputs/pcacfmda_data/checkpoints/
```

## Cấu trúc thư mục

```text
HPMF_MDA_Base_Full_Project/
├── run_full_base.bat
├── requirements.txt
├── README.md
├── baselines/
│   └── PCACFMDA/
│       └── datasets495/
├── models/
│   ├── README.md
│   └── hpmf_checkpoints/
├── notebooks/
│   └── HPMF_MDA_local_gpu.ipynb
├── scripts/
│   ├── run_full_base_pipeline.py
│   ├── run_pcacfmda_fair_protocol.py
│   └── run_hpmf_pcacfmda_data.py
├── outputs/
└── reference_outputs/
```

## Ý nghĩa các script

- `scripts/run_pcacfmda_fair_protocol.py`: chạy lại PCACFMDA theo protocol
  no-leak. Trong từng fold, positive kiểm thử được che trước khi dựng profile,
  similarity, PCA và classifier.
- `scripts/run_hpmf_pcacfmda_data.py`: chạy HPMF-MDA base trên cùng dữ liệu
  `datasets495`, gồm `Baseline-Feature`, `+ Graph`, `+ PairGate` và
  `Full HPMF-MDA`.
- `scripts/run_full_base_pipeline.py`: gọi hai script trên, sau đó gom kết quả
  thành bảng so sánh.

## Diễn giải kết quả đúng

Mốc cần nhấn mạnh:

```text
Full HPMF-MDA base no-leak > PCACFMDA no-leak
```

Không nên kết luận rằng HPMF-MDA base đã vượt PCACFMDA gốc. PCACFMDA gốc vẫn là
mốc original-style rất cao. Giá trị chính của giai đoạn base là:

- đánh giá no-leak chặt hơn,
- cải thiện recall,
- cải thiện hard-case low-degree,
- tạo nền ổn định để thay Graph branch bằng các variant mạnh hơn.

## Yêu cầu môi trường

- Windows.
- Python 3.10+.
- Internet trong lần chạy đầu để cài thư viện bằng `pip`.
- GPU CUDA là tùy chọn. Nếu không có GPU, script sẽ chạy bằng CPU nhưng có thể
  lâu hơn đáng kể.

## Lưu ý thời gian chạy

Pipeline chạy đủ 5-fold và 4 ablation HPMF-MDA nên có thể mất khá lâu, đặc biệt
khi chạy CPU. Nếu chỉ muốn smoke test nhanh, chỉnh `CFG.max_folds` hoặc
`CFG.epochs` trong notebook trước khi chạy `scripts/run_hpmf_pcacfmda_data.py`.

## Reference outputs included

This package also includes precomputed reference outputs from the source repo:

```text
reference_outputs/pcacfmda_data_metrics/
reference_outputs/pcacfmda_no_leak_metrics/
reference_outputs/pcacfmda_original_5fold/PCACFMDA.csv
```

Pretrained/reference HPMF checkpoints are included under:

```text
models/hpmf_checkpoints/
```

The `reference_outputs/` files are for checking and comparison only. A fresh
run with `run_full_base.bat` writes new outputs under `outputs/`.
