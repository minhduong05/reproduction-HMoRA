# HMoRA — Independent Reproduction

Tái dựng HMoRA (ICLR 2025) trên Qwen2-1.5B, so sánh bản gốc và lightweight.

[Notebook Colab](01_HMoRA_Paper_Reproduction_Colab.ipynb) · [Hướng dẫn chạy](HUONG_DAN_HMoRA_COLAB.md) · [Kết quả JSON](results/qwen2_paper_v1.seed42.json)

## Cấu hình thực nghiệm

| Thành phần | Cấu hình đã chạy |
|---|---|
| Backbone / profile | `Qwen/Qwen2-1.5B` / `paper` |
| Training seed | 42 cho mỗi phương pháp |
| Dữ liệu | FLAN population 10M, sampling có hoàn lại |
| Rank / experts / top-k | 8 / 8 / 2 |
| Batch hiệu dụng | 12 = batch 4 × accumulation 3 |
| Optimizer / LR / warmup | AdamW / 2e-5 / 500 steps |
| Source / target tối đa | 1024 / 512 tokens |
| Dropout / label smoothing | 0,1 / 0,1 |
| CGJS | γ balance = 1; γ certainty = 0,4; λ = 0,003 |
| Hierarchy | ε = 4; μ = −2; bounds = (0,2; 0,8) |
| Lightweight | Hydra, shared routers, single LoRA; LoRA+ η_B = 2 |
| Precision | Backbone BF16, adapter FP32 |
| Lịch train | Tối đa 10.000 steps; validation mỗi 200; patience 10 |

## Kết quả chính

Test tại checkpoint tốt nhất theo trung bình 7 validation benchmark. Đơn vị: %.

| Benchmark | HMoRA | Lightweight |
|---|---:|---:|
| MMLU | 54,439 | 54,921 |
| MMLU-Pro | 23,065 | 22,528 |
| ARC-Challenge | 67,321 | 67,065 |
| ARC-Easy | 83,628 | 84,470 |
| OpenBookQA | 63,000 | 64,800 |
| SWAG | 56,800 | 58,050 |
| CommonsenseQA | 66,000 | 68,556 |
| **Trung bình** | **59,179** | **60,056** |
| Paper — trung bình tham khảo | 64,16 | 63,88 |

MMLU/MMLU-Pro dùng macro accuracy; các benchmark còn lại dùng accuracy. Trung bình là mean không trọng số của 7 benchmark. Kết quả chỉ có **một seed**, còn paper báo trung bình 5 lần chạy; **chưa tái lập accuracy paper**.

| Thống kê run | HMoRA | Lightweight |
|---|---:|---:|
| Trainable / backbone | 6,3108% | 3,9091% |
| Best checkpoint (step) | 400 | 600 |
| Dừng sớm (step) | 2400 | 2600 |

## Kết quả phân tích

- **Lightweight:** tăng 0,877 điểm phần trăm mean test, giảm khoảng 38,1% tham số trainable so với bản gốc trong hai run này.
- **Diễn biến train:** train-probe NLL giảm khoảng 2,94 → 2,28 ở cả hai run, nhưng validation đạt đỉnh sớm tại step 400/600.
- **Audit OpenBookQA:** xác nhận đủ cùng 500 câu, nhãn đúng, không truncation; predictions khớp argmax scores đã lưu. Chưa chạy lại forward để xác minh logits.
- **Khoảng cách còn lại:** OpenBookQA thấp hơn paper 20,23/17,40 điểm phần trăm. Có khác biệt về scaling, hybrid alpha, CGJS, task encoder và accumulation giữa triển khai này với code tác giả; chưa xác định nguyên nhân của gap.

Chi tiết: [phân tích gap](analysis/HMoRA_GAP_ANALYSIS_20261110.md) · [audit OpenBookQA](analysis/OPENBOOKQA_AUDIT_20261110.md) · [đối chiếu triển khai](docs/REPRODUCTION_NOTES.md).
