# HMoRA — Independent Reproduction

Bộ mã PyTorch tái dựng **HMoRA: Making LLMs More Effective with Hierarchical Mixture of LoRA Experts (ICLR 2025)** trên Qwen2-1.5B. Project cung cấp notebook Colab tự chứa mã nguồn, công cụ huấn luyện/đánh giá và các kiểm tra để đối chiếu công thức paper với triển khai công khai.

- [Notebook Colab](01_HMoRA_Paper_Reproduction_Colab.ipynb) · [Hướng dẫn sử dụng](HUONG_DAN_HMoRA_COLAB.md)
- [Kết quả có thể đọc bằng máy](results/qwen2_paper_v1.seed42.json) · [Phân tích khoảng cách với paper](analysis/HMoRA_GAP_ANALYSIS_20261110.md)
- [Ghi chú tái lập](docs/REPRODUCTION_NOTES.md) · [Đối chiếu code tác giả](docs/OFFICIAL_ALIGNMENT.md)

## Kết quả thực nghiệm

Đã hoàn tất hai lượt fine-tuning trên Colab: **HMoRA** và **HMoRA lightweight**, mỗi phương pháp dùng **seed 42**, backbone `Qwen/Qwen2-1.5B`, profile `paper`. Bảng dưới được trích trực tiếp từ `result.json` của từng run trong bộ artifacts ngày 10/11/2026.

| Benchmark | HMoRA | HMoRA lightweight |
|---|---:|---:|
| MMLU (macro) | 54.439% | 54.921% |
| MMLU-Pro (macro) | 23.065% | 22.528% |
| ARC-Challenge | 67.321% | 67.065% |
| ARC-Easy | 83.628% | 84.470% |
| OpenBookQA | 63.000% | 64.800% |
| SWAG | 56.800% | 58.050% |
| CommonsenseQA | 66.000% | 68.556% |
| **Trung bình 7 benchmark** | **59.179%** | **60.056%** |

Các số trên là kết quả **một training seed**, không phải mean/std qua nhiều seed. MMLU và MMLU-Pro dùng macro accuracy; trung bình cuối là trung bình không trọng số của 7 benchmark.

Checkpoint tốt nhất được chọn theo trung bình validation ở **step 400** (HMoRA) và **step 600** (lightweight). Hai run dừng sớm lần lượt ở step 2400 và 2600 sau 10 lần validation không cải thiện. Số tham số trainable tương ứng là **97.421.336 (6,3108%)** và **60.344.912 (3,9091%)** so với backbone.

**Chưa đạt accuracy công bố trong paper.** Khác biệt về số seed, sampling FLAN và các phép tính giữa paper/code public giới hạn việc so sánh trực tiếp. Xem [báo cáo phân tích](analysis/HMoRA_GAP_ANALYSIS_20261110.md) và [audit OpenBookQA](analysis/OPENBOOKQA_AUDIT_20261110.md) để biết các kiểm tra đã làm và những điểm chưa xác định được nguyên nhân.

## Chạy trên Colab

Mở [notebook](01_HMoRA_Paper_Reproduction_Colab.ipynb), chọn GPU và làm theo [hướng dẫn](HUONG_DAN_HMoRA_COLAB.md). Mặc định một lần Run all chạy tuần tự hai phương pháp với seed 42. Notebook tạo population FLAN 10M theo tỷ lệ paper, lưu checkpoint/resume trên Drive và hỗ trợ W&B. Tracking routing, gradient LM–aux, expert similarity/rank và probe được thu trong cùng lượt fine-tuning.

Các lệnh CLI bên dưới hỗ trợ thí nghiệm mở rộng và nhiều seed; chúng không mô tả thêm kết quả đã hoàn tất. Manifests nằm trong `manifests/`; dataset, ZIP tải từ Drive và model checkpoints được giữ ngoài Git. Bản tóm tắt trong `results/` lưu đường dẫn nguồn cùng SHA256 của từng `result.json` để đối chiếu với artifacts gốc.

## Cấu hình theo repository tác giả

Để chạy theo **lệnh được tác giả cung cấp**, dùng `configs/official_readme.yaml` (README, batch 1×12, fp32) hoặc `configs/official_run_train.yaml` (run_train.sh, batch 8×2, bf16). Cả hai dùng LR 5e-5, epsilon=2, shift=0, Hydra/shared routers, gamma=(0.98, 0.5), lambda=0.005 và eta_B=1.2. `hmora_official_semantics.yaml` là tên tương thích cho cấu hình README.

Code đã bổ sung left padding, vị trí task encoder theo bảng 5000, dense experts, cặp source/target tổng 1024 tokens, optimizer và cách cộng gradient của upstream. Xem **[hướng dẫn chạy và đối chiếu official](docs/OFFICIAL_ALIGNMENT.md)**. Các mục paper dưới đây tiếp tục mô tả `hmora_base.yaml` và các thí nghiệm paper cũ.

## 1. Phạm vi và cấu trúc

```text
hmora/
  config.py          Cấu hình có kiểm tra hợp lệ
  adapters.py        Single LoRA, independent experts, Hydra, sparse dispatch
  routing.py         Token/task router, hierarchy, thresholds, shared gates
  model.py           Task encoder và gắn adapter vào Qwen2/LLaMA
  losses.py          LM loss, CGJS, GJS và load balancing
  data.py            FLAN mixture, JSONL reader, tokenization, label masking
  benchmarks.py      Chuẩn hóa 7 benchmark, tạo split và macro accuracy
  train.py           Gradient accumulation, validation selection, early stopping
  checkpoint.py      Safetensors, lưu/khôi phục adapter
  evaluate.py        Chấm điểm multiple choice bằng logits A–J
  analysis.py        Entropy, expert usage, tổng hợp nhiều seed
  task_analysis.py   Expert pairs, Tables 12–15 và t-SNE Figure 4
  cli.py             Lệnh sử dụng
configs/             Main model, baseline và ablation
scripts/             Pin revisions, chạy nhiều seed, sinh sweep, smoke test
tests/               Unit tests và train/eval/resume integration test offline
docs/                Đối chiếu paper/code, phạm vi còn cần xác minh
```

| Thành phần paper | Mã tương ứng | Cách kiểm tra |
|---|---|---|
| Eq. 3–5: mixture of LoRA experts | `adapters.py` | So với tổng experts tính tường minh; zero-init giữ nguyên base |
| Eq. 6: task representation | `model.py:TaskEncoder` | Thay target không làm đổi task routing |
| Eq. 7–8: hierarchical hybrid routing | `routing.py` | Kiểm tra alpha theo layer và beta thresholds |
| Eq. 9–12: auxiliary loss | `losses.py` | Phân phối đều, collapse, balanced/certain và padding |
| Eq. 13: loss tổng | `train.py` | LM + token auxiliary + task auxiliary trên effective batch |
| Appendix A: soft/top-2 | `routing.py:topk_gate` | Đúng double-softmax trong Eq. 15 |
| Appendix C: lightweight | `adapters.py`, `model.py`, `train.py` | Hydra A-shared, router shared, single LoRA, LR cho B |
| Section 4: chọn best checkpoint | `train.py` | Chỉ validation quyết định best; test chạy sau khi chọn |
| Appendix E.8 | `task_analysis.py` | Activation share, main expert pair, tỷ lệ task theo threshold |

## 2. Cơ chế model

1. Backbone đóng băng; gắn adapter vào `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.
2. Mỗi expert có A và B; A khởi tạo ngẫu nhiên, B bằng 0.
3. **Task encoder chỉ nhận source/prompt gốc**, kèm một embedding học được khởi tạo từ token `?`. Encoder là Transformer một lớp, 16 heads, FFN bằng 2 lần hidden size.
4. Token router nhìn hidden states của cả prompt và target khi teacher forcing. Task router dùng cùng task representation cho toàn bộ chuỗi.
5. Trộn hai phân phối bằng alpha theo độ sâu; sau đó áp dụng top-2. Layer có alpha dưới 0.2 chỉ tạo token router; trên 0.8 chỉ tạo task router.
6. LM loss chỉ tính trên target; padding và prompt có label `-100`. Loss router bỏ padding.

Không cần nhãn task cho huấn luyện router. `task_name` chỉ dùng khi chuẩn bị/phân tích dữ liệu.

### Loss CGJS

Với các phân phối router p và E experts:

\[
H_m=H\!\left(\frac1N\sum_i p_i\right),\qquad H_p=\frac1N\sum_i H(p_i).
\]

\[
\mathcal L_{aux}=\frac{\max\{(\gamma_b-\gamma_c)\log E-\min(H_m,\gamma_b\log E)+\max(H_p,\gamma_c\log E),0\}}{\log E}.
\]

Áp dụng **riêng cho từng router token và task**, rồi cộng loss. Không tính CGJS trên gate hybrid cuối cùng để thay thế hai loss này.

Task auxiliary được tính lại trên cả effective batch 12, vì mỗi source chỉ tạo một routing decision. Nếu tính riêng cho từng microbatch kích thước 1 thì balancing của task router không còn đúng ý nghĩa. Token auxiliary tính trên từng microbatch như quy trình tham chiếu; vì loss có entropy phi tuyến, gradient accumulation **không** làm thống kê token router tương đương batch vật lý 12.

### Hai chế độ tính toán

| Cấu hình | Alpha hybrid | Ngưỡng certainty | Hệ số adapter |
|---|---|---|---|
| `hmora_base.yaml` | Cố định theo Eq. 8 | Chặn **sau khi lấy trung bình**, Eq. 11 | 1, đúng Eq. 3 |
| `official_readme.yaml` / `hmora_official_semantics.yaml` | Logit alpha được học | Chặn **từng mẫu rồi lấy trung bình**, như public code | `lora_alpha/sqrt(rank)` |

Hai protocol này có cấu hình và luồng train khác nhau. Chế độ official đã được đối chiếu logits/loss/gradient với source tác giả trên tiny model CPU, nhưng chưa cam kết trùng bit-for-bit cả quá trình train. Đọc [docs/OFFICIAL_ALIGNMENT.md](docs/OFFICIAL_ALIGNMENT.md) và [docs/REPRODUCTION_NOTES.md](docs/REPRODUCTION_NOTES.md) trước khi so số.

## 3. Cài đặt và kiểm tra nhanh

Python 3.10–3.12, PyTorch tương thích GPU của bạn. Môi trường đã kiểm thử: Python 3.12, Torch 2.5.1 CPU, Transformers 4.44.2, Datasets 2.21.0.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/smoke.py
```

Windows PowerShell: thay lệnh activate bằng `.venv\Scripts\Activate.ps1`.

`smoke.py` không tải model/dataset, không cần GPU. Nó chỉ chứng minh forward/backward và optimizer chạy, không phải thực nghiệm của paper.

Trainer hiện là **single GPU**, không hỗ trợ DDP/FSDP/QLoRA hoặc checkpointing backbone/router. Build `2026-11-09-expert-memory-v2` dùng recomputation riêng cho toán sparse expert và chunked CE; router/dropout vẫn chỉ chạy một lần. Dùng backbone gốc, không lượng tử hóa, cho lượt đối chiếu đầu tiên. Paper dùng A40; cần đo VRAM thực tế theo batch/sequence của bạn và ghi rõ triển khai khi báo throughput/VRAM. Nếu giảm batch vật lý từ 4 xuống 1 và tăng accumulation từ 3 lên 12, thống kê token auxiliary sẽ thay đổi; ghi nhận đây là thay đổi protocol.

## 4. Khóa phiên bản model và dữ liệu

Không dùng nhánh `main` thay đổi theo thời gian để báo cáo kết quả cuối cùng. Chạy:

```bash
python scripts/pin_revisions.py --config configs/hmora_base.yaml
```

Đầu ra:

- `configs/pinned_hmora_base.yaml`: model revision cụ thể.
- `configs/pinned_data_revisions.json`: revision FLAN.
- `configs/pinned_benchmark_revisions.json`: revision của 7 benchmark.

Các cấu hình mẫu khác cần dùng **cùng model commit**. Các file `pinned_*` nếu có sẵn trong gói ghi lại thời điểm chuẩn bị project; bạn có thể pin lại và lưu cùng thực nghiệm.

## 5. Chuẩn bị FLAN và benchmark

### FLAN

Paper trỏ tới `sordonia/flan-10k-flat`. Tên có chữ 10k nhưng bản public có khoảng 10.9 triệu dòng, không phải 10 nghìn dòng. Lệnh chuẩn bị:

```bash
python -m hmora.cli prepare-flan --revision COMMIT_FLAN --output data/flan --rows 10000000 --seed 42
```

Thay `COMMIT_FLAN` bằng SHA trong `pinned_data_revisions.json`.

Mixture theo Table 5: T0-SF 52.5%, Muffin 31.5%, SNI 10.4%, CoT 5.6%. Mapping metadata được khai báo trong `data.py`; giá trị lạ gây lỗi để yêu cầu kiểm tra. Bộ chuẩn bị chia các pool rồi lấy mẫu trong pool **có hoàn lại**, ghi rõ trong manifest. Đây là chính sách tái dựng vì paper không công bố danh sách 10M mẫu hoặc thuật toán sampling đầy đủ. Không khẳng định danh sách này trùng tác giả.

Chú ý: bước này đọc toàn dataset và tạo JSONL/pool trung gian, có thể cần hàng chục GB đĩa và thời gian đáng kể. Giữ các pool để truy vết hoặc xóa chúng sau khi `train_manifest.json` và `train.jsonl` đã được kiểm tra. `--rows 1000` giảm đầu ra nhưng vẫn quét nguồn; để debug offline dùng `scripts/smoke.py`.

Mặc định giữ các giá trị trường `split` trong public FLAN như dataset nguồn. `--train-split-only` lọc metadata này nhưng tạo một protocol khác; quyết định này được ghi trong manifest. Cần kiểm tra contamination với benchmark trước khi gọi các task là "unseen".

### Benchmark

```bash
python -m hmora.cli prepare-benchmarks \
  --revisions configs/pinned_benchmark_revisions.json \
  --output data/benchmarks --seed 42
```

| Benchmark | Validation | Test dùng báo cáo | Metric |
|---|---:|---:|---|
| MMLU | 300 | 2000 | Macro accuracy theo subject |
| MMLU-Pro | 70 | 2000 | Macro accuracy theo category |
| ARC-Challenge | 299 | 1172 | Accuracy |
| ARC-Easy | 570 | 2376 | Accuracy |
| OpenBookQA | 500 | 500 | Accuracy |
| SWAG | 300 | 2000 | Accuracy |
| CommonsenseQA | 300 | 900 | Accuracy |

SWAG và CommonsenseQA dùng **hai phần không giao nhau từ validation gốc** vì test public không có nhãn cần để chấm. Chỉ số mẫu, nguồn split, revision, fingerprint và SHA256 được lưu trong `benchmark_manifest.json`. Giữ cố định các subset này cho mọi baseline/seed; không lấy lại mỗi seed.

Đánh giá theo public evaluator: zero-shot, logits cho nhãn A–J. Dùng macro cho MMLU/MMLU-Pro, trung bình 7 accuracy để chọn checkpoint. Không thay bằng accuracy gộp tất cả câu hoặc few-shot/CoT evaluation.

`official_eval_human` giữ tên role `human` trong formatter eval public; train mặc định `qwen_user` dùng `user`. Đây là điểm cần audit. Có thể dùng `qwen_user` thống nhất, nhưng đó là một thí nghiệm khác và phải áp dụng cho mọi phương pháp.

## 6. Huấn luyện và chọn checkpoint

```bash
python -m hmora.cli train --config configs/pinned_hmora_base.yaml
```

Các giá trị chính: rank=8, E=8, top-2, epsilon=4, mu=-2, beta=(0.2,0.8), gamma_b=1, gamma_c=0.4, lambda=0.003; LR=2e-5, warmup=500, AdamW, dropout=0.1, label smoothing=0.1, effective batch=12, source tối đa 1024 và target tối đa 512.

Train tối đa 10,000 **optimizer steps**, đánh giá validation mỗi 200 bước, dừng sau 10 lần đánh giá không cải thiện. Khôi phục `best` theo trung bình 7 benchmark rồi mới đánh giá test. Không dùng test để chọn hyperparameter.

Mỗi run tạo:

- `run_config.json`, `environment.json`: cấu hình, phiên bản, GPU, model commit, parameter counts, hash dữ liệu.
- `history.jsonl`: LM/token/task losses, gradient norm, thời gian, VRAM và các mốc validation.
- `best/`: adapter tốt nhất và tokenizer.
- `last/`: checkpoint gần nhất tại mốc validation và optimizer/scheduler/RNG để resume.
- `test/*.jsonl`, `test/metrics.json`, `result.json`: prediction và số đo cuối cùng.

Khôi phục sau gián đoạn, dùng đúng config/output/seed:

```bash
python -m hmora.cli train --config configs/pinned_hmora_base.yaml --resume runs/hmora_base/seed42/last
```

Resume quay về mốc validation gần nhất, không phải mọi microstep. Unit test kiểm tra khôi phục cho trọng số giống hệt chạy liên tục trên tiny model CPU. History có thể chứa đoạn đã log sau checkpoint trước khi crash; dùng `step` và checkpoint metadata để loại đoạn lặp khi phân tích.

## 7. Baseline, lightweight và ablation

| Mục tiêu | Config |
|---|---|
| HMoRA đầy đủ | `hmora_base.yaml` |
| HMoRA lightweight cả 3 thiết kế + LoRA+ | `hmora_light.yaml` |
| Full fine-tuning | `full_ft.yaml` |
| LoRA rank 8/64 | `lora_r8.yaml`, `lora_r64.yaml` |
| MoLoRA, MixLoRA, HydraLoRA | `molora.yaml`, `mixlora.yaml`, `hydralora.yaml` |
| Chỉ token/task router | `token_only.yaml`, `task_only.yaml` |
| Không auxiliary / GJS không constrain | `no_aux.yaml`, `gjs_unconstrained.yaml` |
| Constant hoặc reverse hierarchy | `constant_hybrid.yaml`, `reverse_hierarchy.yaml` |
| Mỗi lightweight riêng | `light_hydra_only.yaml`, `light_single_only.yaml`, `light_sharing_only.yaml` |
| Table 1 | Các file `route_*.yaml` |

Baseline ở đây là **tái dựng kiến trúc theo Appendix E.2**, dùng chung framework để dễ đối chiếu. Chưa tái lập toàn bộ implementation/tuning riêng của từng bài baseline; paper không công bố search space đầy đủ. Chưa được gọi kết quả baseline này là tương đương chính xác baseline của tác giả.

Sinh thêm sweep:

```bash
python scripts/make_sweeps.py --base configs/pinned_hmora_base.yaml
```

Bao gồm gamma_c ở Table 8, epsilon/mu ở Table 9, eta_B ở Table 10, tắt riêng task auxiliary ở Table 3, và template E.7 cho LLaMA 3.2 1B. **E.7 chưa được xác minh**: cần quyền model, pin revision LLaMA và xác nhận prompt format. Đừng dùng prompt Qwen cho LLaMA mà không kiểm chứng.

Để chạy đúng 5 seed:

```bash
python scripts/run_seeds.py --config configs/pinned_hmora_base.yaml \
  --output-root runs/hmora_base --seeds 42 43 44 45 46
```

Danh sách seed này là lựa chọn tái dựng, không phải seed do paper công bố. Script chạy tuần tự, dừng khi run lỗi, sau đó tổng hợp mean và sample standard deviation.

## 8. Phân tích routing và Appendix E.8

```bash
python -m pip install -e '.[plots]'
python -m hmora.cli inspect-routing --checkpoint runs/hmora_base/seed42/best \
  --data data/benchmarks/test/mmlu.jsonl --limit 100 --output runs/routing.json
python -m hmora.cli plot-routing --input runs/routing.json --output runs/routing.png
```

Không dùng subset MMLU 2000 câu để thay cho 57 x 100 câu ở E.8. Chuẩn bị riêng từ full labelled MMLU test:

```bash
python -m hmora.cli prepare-task-probe --revision COMMIT_MMLU \
  --output data/mmlu_task_probe.jsonl --seed 42
python -m hmora.cli analyze-task-routing --checkpoint runs/hmora_base/seed42/best \
  --data data/mmlu_task_probe.jsonl --output runs/task_pairs.json
python -m hmora.cli plot-task-tsne --input runs/task_pairs.json --output runs/task_tsne.png
```

Mặc định chọn task router cuối cùng theo thứ tự module; file kết quả ghi chính xác router key, có thể truyền `--router layer_27_down_proj`. Paper không nêu đủ chi tiết module cho mọi phân tích E.8; giữ cùng router khi so phương pháp.

Kết quả chứa tỷ lệ activation theo expert (Table 12), tỷ lệ task có main expert pair đạt 0.7/0.8/0.9/1 (Table 13), nhóm MEP và tỷ lệ recognizable (Tables 14–15), cùng toàn bộ phân phối để vẽ t-SNE sáu task ở Figure 4.

**Không suy luận khả năng phân biệt task chỉ từ MEP=100%**: model collapse vào một pair cho mọi task cũng cho con số đó. Cần xem đồng thời expert usage và số nhóm. Probe trên test dùng cho phân tích sau huấn luyện, không dùng chọn checkpoint/hyperparameter.

## 9. Thứ tự thực hiện khuyến nghị

1. Chạy tests và tiny smoke.
2. Khóa revision, tạo benchmark manifest một lần; audit FLAN và prompt format.
3. Chạy Qwen2-1.5B frozen/LoRA nhỏ để kiểm tra tokenizer, metric và VRAM; đây là lượt debug, không báo cáo thay paper.
4. Chạy HMoRA base và lightweight một seed; so parameter counts với paper (6.31% và 3.90%) và điều tra sai khác trước khi mở rộng.
5. Chạy các baseline cùng dữ liệu/protocol, chọn hyperparameter bằng validation.
6. Chạy 5 seed cho cấu hình đã chốt; xuất mean/std.
7. Chạy ablation và routing analysis; chỉ sau đó kết luận điểm yếu hay đề xuất phương pháp mới.

Không cần train lại backbone từ đầu. "Code lại" ở đây là code phương pháp fine-tuning; trọng số Qwen2 pretrained vẫn lấy từ nhà phát hành.

## Nguồn

- Paper đính kèm: `3690_HMoRA_Making_LLMs_More_Ef.pdf`, đặc biệt Sections 3–4 và Appendices A–E.
- Public implementation: https://github.com/LiaoMengqi/HMoRA ; commit được audit trong `docs/SOURCE_AUDIT.json`.
- FLAN: https://huggingface.co/datasets/sordonia/flan-10k-flat

Project này không phân phối lại paper, slides, dataset, model weights hoặc mã nguồn tác giả.

### Kiểm tra số tham số và hiệu năng

`docs/PARAMETER_COUNTS.json` được tính bằng Qwen2-1.5B config trên meta device, không cần tải weights:

| Phương pháp | Trainable tính được / backbone |
|---|---:|
| HMoRA base | 6.3108% |
| HMoRA lightweight | 3.9091% |
| LoRA r=8 / r=64 | 0.5981% / 4.7845% |
| MoLoRA / MixLoRA / HydraLoRA | 3.8299% / 3.9710% / 3.2022% |

Các tỷ lệ gần Table 2 là kiểm tra kiến trúc hữu ích; chúng không chứng minh accuracy tái lập. Lightweight là 3.9091% trong implementation này, so với 3.90% được paper ghi; giữ nguyên số thực đo, không chỉnh số cho khớp.

Sau khi có log đủ 1000 optimizer steps trên cùng phần cứng/dữ liệu:

```bash
python scripts/summarize_efficiency.py --runs runs/hmora_base/seed42 runs/hmora_light/seed42 \
  --steps 1000 --output runs/efficiency.json
```

Thời gian cộng từ `training_step_seconds`, loại thời gian validation/checkpoint. Không so trực tiếp thời gian sparse kernels trong project này với thời gian dense implementation của tác giả.
