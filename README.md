# HMoRA — Independent Reproduction

Tái dựng HMoRA (ICLR 2025) trên Qwen2-1.5B, so sánh bản gốc và lightweight.

[Notebook Colab](01_HMoRA_Paper_Reproduction_Colab.ipynb) · [Hướng dẫn chạy](HUONG_DAN_HMoRA_COLAB.md) · [Kết quả JSON](results/qwen2_paper_v1.seed42.json)

**Lần 2 đã hoàn tất:** [Notebook 02](02_HMoRA_Author_Code_Base_Colab.ipynb) · [Hướng dẫn 02](HUONG_DAN_02_HMoRA_AUTHOR_COLAB.md) · [Kết quả JSON](results/qwen2_author_base_seed42_v3.seed42.json) · [Audit và giới hạn](docs/AUTHOR_RUN_RESULTS.md).

## Kết quả lần 2 — HMoRA gốc bằng code tác giả

Run `qwen2_author_base_seed42_v3`, seed42, dùng trực tiếp lớp HMoRA/evaluator và các hàm hỗ trợ example_train.py tại upstream commit `71b45b63f58a7ca30d1ec834174eeca16587a694`. Siêu tham số thí nghiệm và lịch validation/best/early stopping theo paper; không bật lightweight.

Test tại **best checkpoint step3000**, dừng sớm ở **step5000**. Đơn vị: %. Δ = lần2 − paper, điểm phần trăm.

| Benchmark | HMoRA paper | Lần 1: HMoRA | Lần 2: HMoRA native | Δ lần 2 |
|---|---:|---:|---:|---:|
| MMLU | 54.63 | 54.439 | 53.634 | -0.996 |
| MMLU-Pro | 26.59 | 23.065 | 23.119 | -3.471 |
| ARC-Challenge | 71.47 | 67.321 | 68.686 | -2.784 |
| ARC-Easy | 85.87 | 83.628 | 84.343 | -1.527 |
| OpenBookQA | 83.23 | 63.000 | 66.800 | -16.430 |
| SWAG | 55.28 | 56.800 | 58.750 | +3.470 |
| CommonsenseQA | 72.08 | 66.000 | 71.000 | -1.080 |
| **Trung bình** | **64.16** | **59.179** | **60.905** | **-3.255** |

Mean test lần2 tăng **1,726 điểm phần trăm** so với HMoRA gốc lần1. OpenBookQA tăng **3,8 điểm** (315→334/500câu đúng), nhưng vẫn thấp hơn paper **16,43 điểm**. **Chưa tái lập accuracy của paper.**

Cả hai đợt chỉ có một seed; paper báo trung bình5lần chạy. Lần1 và lần2 thay đổi implementation, precision và thứ tự dữ liệu nên không phải ablation chỉ thay một yếu tố. MMLU/MMLU-Pro dùng macro accuracy, các tập còn lại dùng accuracy; mean không trọng số của7benchmark.

### Cấu hình và kiểm chứng lần 2

- Qwen2-1.5B base, A10080GB, FP32; trainable/backbone **6,3108%**.
- Rank8/expert8/top2; batch4×accumulation3; LR2e-5, warmup500; dropout/label smoothing0,1; gamma1/0,4, lambda0,003, epsilon4/mu−2.
- Native pair tokenization: tổng source–target1024, task source1024, task auxiliary1000; không áp dụng target hard cap512 riêng ở đường native.
- Best validation mean **60,666%**;36.000lượt mẫu tại best,60.000lượt khi kết thúc.
- W&B ghi chỉ số chính; logs/probes và PNG/PDF được tạo trong cùng run.
- Tiny CPU: **73tests toàn project,10tests từ notebook**, gồm đối chiếu với chính train() upstream, tracking/RNG, resume và tạo hình. Test CPU không chứng minh full CUDA parity hoặc accuracy paper.

### Giới hạn dữ liệu của lần 2

- Nguồn FLAN và quotas theo paper, nhưng chưa khôi phục được sampled indices/final processed dataset gốc.
- Audit đủ500câu OpenBookQA: source/options/labels khớp official pinned data; predictions/argmax và metrics cả7benchmark khớp.
- **17/500 question stems** xuất hiện trong source/target của các training pairs OpenBookQA-related; **16** còn trong retained input. Chưa thấy cùng question và đủ4choice texts trong một retained input. Đây là question-level exposure, không phải bằng chứng học thuộc17fullMCQ/gold labels.
- 7.156/36.000lượt tại best mang original validation/test metadata. Run không nên được gọi là đánh giá held-out hoàn toàn sạch.
- Native scorer dùng fixed option counts; một ARC-E gold ởoption thứ5 không được chấm. OpenBookQA luôn4options nên giới hạn này không giải thích gap OpenBookQA.

[Tóm tắt audit và nguồn tham khảo](docs/AUTHOR_RUN_RESULTS.md). Raw ZIP, weights/checkpoints, cache và logs chi tiết không được đóng gói trong repository.

## Cấu hình lần 1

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

## Kết quả lần 1

Test tại checkpoint tốt nhất theo trung bình 7 validation benchmark. Đơn vị: %.

| Benchmark | HMoRA paper | HMoRA thực nghiệm | Δ HMoRA | LW paper | LW thực nghiệm | Δ LW |
|---|---:|---:|---:|---:|---:|---:|
| MMLU | 54.63 | 54.439 | -0.191 | 54.02 | 54.921 | +0.901 |
| MMLU-Pro | 26.59 | 23.065 | -3.525 | 25.61 | 22.528 | -3.082 |
| ARC-Challenge | 71.47 | 67.321 | -4.149 | 70.73 | 67.065 | -3.665 |
| ARC-Easy | 85.87 | 83.628 | -2.242 | 85.63 | 84.470 | -1.160 |
| OpenBookQA | 83.23 | 63.000 | -20.230 | 82.20 | 64.800 | -17.400 |
| SWAG | 55.28 | 56.800 | +1.520 | 56.40 | 58.050 | +1.650 |
| CommonsenseQA | 72.08 | 66.000 | -6.080 | 72.59 | 68.556 | -4.034 |
| **Trung bình** | **64.16** | **59.179** | **-4.981** | **63.88** | **60.056** | **-3.824** |

LW = lightweight; **Δ = thực nghiệm − paper**, đơn vị điểm phần trăm, làm tròn 3 chữ số thập phân.

Nguồn so sánh: Table 2 trong [paper](3690_HMoRA_Making_LLMs_More_Ef.pdf). Mean test thực nghiệm thấp hơn paper **4,981** điểm phần trăm (HMoRA) và **3,824** điểm phần trăm (lightweight).

MMLU/MMLU-Pro dùng macro accuracy; các benchmark còn lại dùng accuracy. Trung bình là mean không trọng số của 7 benchmark. Kết quả chỉ có **một seed**, còn paper báo trung bình 5 lần chạy; **chưa tái lập accuracy paper**.

| Thống kê run | HMoRA | Lightweight |
|---|---:|---:|
| Trainable / backbone | 6,3108% | 3,9091% |
| Best checkpoint (step) | 400 | 600 |
| Dừng sớm (step) | 2400 | 2600 |

## Phân tích lần 1

- **Lightweight:** tăng 0,877 điểm phần trăm mean test, giảm khoảng 38,1% tham số trainable so với bản gốc trong hai run này.
- **Diễn biến train:** train-probe NLL giảm khoảng 2,94 → 2,28 ở cả hai run, nhưng validation đạt đỉnh sớm tại step 400/600.
- **Audit OpenBookQA:** xác nhận đủ cùng 500 câu, nhãn đúng, không truncation; predictions khớp argmax scores đã lưu. Chưa chạy lại forward để xác minh logits.
- **Khoảng cách còn lại:** OpenBookQA thấp hơn paper 20,23/17,40 điểm phần trăm. Có khác biệt về scaling, hybrid alpha, CGJS, task encoder và accumulation giữa triển khai này với code tác giả; chưa xác định nguyên nhân của gap.

Chi tiết: [phân tích gap](analysis/HMoRA_GAP_ANALYSIS_20261110.md) · [audit OpenBookQA](analysis/OPENBOOKQA_AUDIT_20261110.md) · [đối chiếu triển khai](docs/REPRODUCTION_NOTES.md).
