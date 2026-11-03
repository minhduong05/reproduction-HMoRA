# Cấu hình và hành vi theo repository tác giả

Nguồn đối chiếu: [LiaoMengqi/HMoRA](https://github.com/LiaoMengqi/HMoRA/tree/71b45b63f58a7ca30d1ec834174eeca16587a694), commit `71b45b63f58a7ca30d1ec834174eeca16587a694`.
Đây là HEAD của repo tác giả được kiểm tra ngày 03/11/2026. Hai lệnh public khác nhau; không dùng tham số paper để thay cho tham số các lệnh này.

## Chọn cấu hình

| | `configs/official_readme.yaml` | `configs/official_run_train.yaml` |
|---|---|---|
| Lệnh nguồn | README Quick Start / `example_train.py` | `run_train.sh` / `train.py` |
| Model | Qwen2-1.5B, pin revision trong project | Cùng model; script gốc dùng đường dẫn local |
| Dữ liệu | `dataset/example_data.parquet` hoặc parquet source/target của bạn | ARC-E, ARC-C, BoolQ, OpenBookQA, PIQA train, proportional |
| Batch × accumulation | 1 × 12 | 8 × 2 |
| `max_steps` / `num_epochs` | 10000 / 1 | 100000 / 2 |
| Precision | fp32, như lệnh README không bật AMP | Toàn bộ model chuyển bf16, có autocast |
| LR / warmup / scheduler | 5e-5 / 500 / constant_with_warmup | Giống README |
| Clip gradient | Tắt, đúng default argparse | Tắt |
| Checkpoint | Trọng số cuối | Trọng số cuối |

`configs/hmora_official_semantics.yaml` là tên tương thích cho cấu hình README, có nội dung giống `official_readme.yaml`. Các cấu hình `hmora_base`, `hmora_light` và baseline/sweep cũ vẫn là protocol paper được mô tả ở `REPRODUCTION_NOTES.md`; không tự đổi những thí nghiệm đó thành lệnh README.

Cả hai cấu hình official dùng rank 8, 8 experts, top-2, Hydra A chung, router QKV chung và up/gate chung, LoRA đơn cho `o_proj/down_proj`; epsilon=2, shift=0, ngưỡng alpha 0.2/0.8; gamma balance=0.98, certainty=0.5 cho cả hai nhánh; lambda=0.005, eta_B=1.2, dropout=0.1, label smoothing=0.1, AdamW weight decay=0.01 cho **mọi** tham số trainable.

## Chạy cấu hình README

Cài project trong môi trường Python rồi lấy dataset mẫu từ checkout tác giả:

```powershell
python -m pip install -e '.[dev]'
git clone https://github.com/LiaoMengqi/HMoRA.git ../HMoRA_author_reference
git -C ../HMoRA_author_reference checkout 71b45b63f58a7ca30d1ec834174eeca16587a694
New-Item -ItemType Directory -Force data/official
Copy-Item ../HMoRA_author_reference/dataset/example_data.parquet data/official/example_data.parquet
python -m hmora.cli train --config configs/official_readme.yaml
```

Dataset mẫu của tác giả có 7192 hàng. Với một epoch, batch=1 và accumulation=12, lệnh kết thúc sau **599 optimizer steps**, dù `max_steps=10000`. Đổi dataset/num_epochs nếu muốn chạy lâu hơn; đó là thay đổi cấu hình có chủ đích. Không có huấn luyện model 1.5B nào được chạy trong lượt sửa code này.

Đầu ra gồm `last/`, optimizer/RNG để resume, `history.jsonl` và `result.json`. Không yêu cầu benchmark để train, không chọn `best` bằng validation và không tự chạy test, đúng luồng các training script public. Có thể chạy `evaluate --checkpoint .../last` riêng sau khi chuẩn bị benchmark của project.

## Chạy cấu hình run_train.sh

Script gốc hardcode các đường dẫn `/path/to/your/data/...`. Cung cấp **train split** tương ứng dưới dạng parquet, sửa đường dẫn trong `configs/official_multitask_sources.example.json`, rồi chạy:

```powershell
python -m hmora.cli prepare-official-multitask --sources configs/official_multitask_sources.example.json
python -m hmora.cli train --config configs/official_run_train.yaml
```

Mỗi giá trị trong JSON có thể là một filename hoặc danh sách shard. Bộ chuẩn bị ghép đủ hàng theo thứ tự ARC-E, ARC-C, BoolQ, OBQA, PIQA rồi shuffle bằng Python seed 42, đúng `MultiTaskDatasets(sample_strategy="proportional")`. Manifest ghi số hàng và SHA256 các file nguồn/đầu ra. Giữ nguyên target số của một số hàng ARC và formatter BoolQ chỉ dùng question như upstream. Không thay mixture này bằng FLAN.

## Các hành vi đã đối chiếu

- Alpha của layer hybrid là tham số học được; phân loại token/task/hybrid được quyết định khi khởi tạo.
- Scaling cả LoRA đơn và mixture là `lora_alpha / sqrt(rank)`; forward official tính dense như upstream, trộn gate trước top-k và softmax lần hai trên top-k probabilities.
- Task encoder Transformer dùng 16 heads, FFN 2×hidden, sequence-first; sinusoidal positions lấy đuôi bảng 5000, task embedding `?` nối sau source. Tokenizer left padding.
- CGJS chặn entropy từng mẫu trước khi lấy trung bình. Nhánh token/task có gamma riêng, tính theo dtype gốc. Không ép softmax official sang fp32.
- Train tokenize cặp prompt/target bằng API tokenizer, `truncation=True` (longest-first), budget **tổng 1024**, target nối chuỗi literal `<|endoftext|>`. Labels loại những vị trí có token_type_id=0.
- Task input chính tối đa 1024; task auxiliary tính lại trên source của cả accumulation với tối đa 1000 tokens.
- LM/token auxiliary backward **không chia accumulation_steps**; chỉ chia số loss dùng để log. Task auxiliary backward một lần cho cả batch tích lũy. Đây là hành vi code public, không phải gradient trung bình thông thường.
- DataLoader giữ batch cuối không đủ số mẫu; accumulation có thể đi qua ranh giới epoch. Dừng theo số epoch hoặc điều kiện strict `step > max_steps`; bỏ accumulation cuối chưa đủ bước.
- Evaluator dùng role `human`, không truncate, logits A–J và số options cố định theo benchmark như evaluator public. Left padding làm vị trí cuối tensor là token thực; implementation vẫn hỗ trợ right padding của protocol paper.

## Kiểm chứng và giới hạn

`tests/test_official_reference.py` đọc trực tiếp các lớp từ checkout upstream để so sánh với code local. Test gán cùng trọng số, dùng B khác 0 và left padding, rồi đối chiếu logits, số tham số trainable, CGJS và gradient task encoder/alpha/B cho cả Hydra và independent experts. Test khác so các giá trị YAML với flags thực sự trong README và run_train.sh, không chỉ so với một bảng giá trị tự khai báo.

```powershell
$env:HMORA_UPSTREAM = (Resolve-Path ../HMoRA_author_reference).Path
python -m pytest -q --junitxml=docs/test-results.xml
```

Nếu không có checkout upstream, năm test đối chiếu nguồn được skip; các test offline khác vẫn chạy. Bộ test đối chiếu model dùng CPU/fp32; CGJS còn được so sánh chính xác cả giá trị và gradient ở CPU/bf16. Chưa xác minh numerical parity toàn model trên CUDA/bf16 hoặc kết quả accuracy 1.5B.

Project giữ wrapper, tên/layout checkpoint safetensors, seed mặc định 42 và sampler có generator riêng để resume ổn định. Thứ tự khởi tạo tham số, random dropout và thứ tự mẫu vì vậy không được cam kết trùng bit-for-bit với upstream; checkpoint của hai repo không nạp chéo trực tiếp. Bản gốc dùng Torch 2.0.1/Datasets 2.18.0, môi trường test local dùng Torch 2.5.1/Datasets 2.21.0. Model revision và manifest được pin thêm để truy vết. CLI vẫn hỗ trợ Qwen2/LLaMA; chưa thêm BLOOM. Những điểm này không phải bằng chứng đã tái lập accuracy paper.
