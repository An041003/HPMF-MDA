# Model Notes

Mô hình HPMF-MDA base hiện được định nghĩa trong notebook:

```text
notebooks/HPMF_MDA_local_gpu.ipynb
```

Script `scripts/run_hpmf_pcacfmda_data.py` đọc các cell định nghĩa model từ
notebook này, sau đó huấn luyện các cấu hình:

- `Baseline-Feature`
- `+ Graph`
- `+ PairGate`
- `Full HPMF-MDA`

Sau khi chạy `run_full_base.bat`, checkpoint mô hình sẽ được sinh tại:

```text
outputs/pcacfmda_data/checkpoints/
```

Checkpoint chứa `model_state`, cấu hình huấn luyện và flags của từng ablation.

Gói này cũng kèm checkpoint tham chiếu đã chạy sẵn tại:

```text
models/hpmf_checkpoints/
```

Các checkpoint này dùng để đối chiếu hoặc nạp lại mô hình khi không muốn huấn luyện
lại ngay từ đầu.
