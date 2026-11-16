# Hướng dẫn notebook 02: HMoRA gốc bằng code tác giả

Notebook: [02_HMoRA_Author_Code_Base_Colab.ipynb](02_HMoRA_Author_Code_Base_Colab.ipynb).

Run seed42 đã hoàn tất: mean test60,905%, best step3000/dừng5000. Xem [kết quả và giới hạn dữ liệu](docs/AUTHOR_RUN_RESULTS.md) trước khi diễn giải score; phát hiện question-level train–test exposure, chưa tái lập accuracy paper. Các mô tả kiểm thử khi soạn notebook bên dưới không thay thế kết quả thực nghiệm này.

**Bản kiểm tra cuối v3:** giữ thuật toán/siêu tham số native đã đối chiếu; thêm cell13.1 để tự vẽ hình sau train. W&B chỉ nhận loss/LR/grad norm, validation/calibration, timing/VRAM và routing/probe tổng hợp; toàn bộ logs chi tiết vẫn lưu trên Drive. Không cần fine-tune lần hai để lấy hình.

Cell13.1 lưu PNG160dpi và PDF trong `hmora_base_author/seed42/figures/`, gồm so paper từng benchmark, loss/validation, entropy và utilization prompt/target ở layer0/12/27, expert cosine/CKA, gradient conflict, effective rank và reliability. `figure_manifest.json` ghi scope mỗi hình. Hình expert theo snapshot có nhãn step, không mặc định là best. t-SNE lấy probabilities từ fixed TRAIN probe ở best checkpoint được khôi phục; không phải MMLU57unseen tasks/Figure4 paper và không chứng minh task specialization chỉ từ cụm2D. Nếu ít hơn8probe hoặc probabilities không biến thiên thì không vẽ t-SNE. Những hình này đọc logs trên CPU, không nạp lại backbone.

V3 dùng experiment mới `qwen2_author_base_seed42_v3`; nếu đã chạy buildv1/v2, giữ nguyên notebook của build đó để resume, không chép support code mới vào run đang dở. Sau khi DONE, có thể giải phóng GPU và chạy lại các cell đọc kết quả/biểu đồ trên CPU sau mount Drive và tạo support files.
Build: **2026-11-15-author-native-final-v3**. Chỉ một run: **HMoRA gốc, seed42**. Không train lightweight.

Bản rà soát15/11 còn gọi trực tiếp `format_source`, `format_target`, `create_scheduler`, `clip_gradients` từ example_train.py đã khóa hash. Test mới thực thi **hàm train() nguyên bản** trên tiny CPU và so từng trainable sau mỗi optimizer update, có dropout/warmup. Vòng điều phối dài hạn vẫn thêm validation/resume/tracking; không tuyên bố chạy nguyên xi script public hoặc đã khôi phục trọn bộ thí nghiệm Table2.

Experiment mặc định mới là `qwen2_author_base_seed42_v3`, tách v1 vì support source thay đổi. Nếu bạn đã train v1 thì giữ notebook/build v1 để resume v1; không thay file hỗ trợ giữa run. Không xóa checkpoint v1 hoặc kết quả01.

## 1. Mục tiêu và giới hạn

Run cũ dùng triển khai độc lập theo cách đọc công thức paper. Run mới dùng trực tiếp các lớp từ repo tác giả tại commit `71b45b63f58a7ca30d1ec834174eeca16587a694`, được clone và kiểm tra SHA256 trước import. Không sửa file model của tác giả, không patch forward, không thay bằng wrapper model viết lại. `AuthorModel` chỉ gọi model native và cung cấp giao diện đo/checkpoint.

Các siêu tham số thí nghiệm chính theo paper cho HMoRA w/o LW. Không sao chép toàn bộ README Quick Start vì lệnh đó bật lightweight và có LR/gamma/epsilon khác Table2. Lịch validation, early stopping và checkpoint best là phần thêm theo paper; public example không có các bước này. Vì vậy tên protocol rõ ràng là **author_code_with_paper_schedule**, không gọi là chạy nguyên script public từng dòng.

Chưa có sampled indices/config Table2 cuối của tác giả, nên không thể hứa đạt accuracy64,16%. Một seed cũng không tái lập trung bình5seeds. Test CPU xác minh các phần triển khai, không chứng minh toàn bộ CUDA/accuracy1.5B.

## 2. Những thay đổi so notebook 01

| Thành phần | 01 | 02 |
|---|---|---|
| Model implementation | Viết lại | Lớp thật từ upstream khóa commit |
| LoRA scaling | 1 | 8/sqrt(8) ≈2,828 |
| Alpha hybrid | Cố định | Học được |
| CGJS floor | Clamp mean | Mean sau clamp từng mẫu, gọi function native |
| Task encoder | Right padding/positions từ0 | Left padding/đuôi bảng5000 như native |
| Accumulation | Backward loss/3 | Giữ native loss.backward() không chia3 |
| Clip/weight decay | Clip1; WD loại một số tensor | Không clip mặc định; WD toàn bộ trainables như native optimizer |
| Train tokenization | Budget source1024/target512 riêng | Tokenize cặp, tổng1024; task source1024, task auxiliary1000 |
| Hàm train hỗ trợ | Phiên bản triển khai lại | Dùng trực tiếp prompt/target/scheduler/clipping của example_train.py |
| Numerical mode | BF16 backbone/compute, trainablesFP32 | Mặc định FP32 như example_train.py |
| Thứ tự mẫu train | Sampler có RNG riêng | DataLoader shuffle dùng RNG chung như code tác giả |
| Evaluator | Hàm viết lại, giới hạn input1024 | Chạy hàm evaluate thật của tác giả, không cắt input |
| Measurements | Lấy mẫu routing/probe | Giữ đủ phép đo + full training exposure + pretrained validation baseline |

`max_target_length=512` vẫn lưu để tham chiếu paper và đặt probe/preflight; nó **không phải hard cap riêng cho training target** ở đường native. Giới hạn thực sự của cặp train là `train_pair_max_length=1024`, như source tác giả.

Kernel attention mặc định `auto`, tức để Transformers chọn như lời gọi from_pretrained của repo trong stack đã pin; backend thực được ghi trong environment. Nó chưa chắc giống kernel của môi trường Torch2.0.1 cũ. TF32 matmul mặc định tắt, CuDNN deterministic theo seed helper tác giả. Mọi thay đổi kernel/precision cần cấu hình run mới.

## 3. Chuẩn bị Colab

1. Upload **notebook02 mới**, Save a copy in Drive. Notebook01 và kết quả cũ giữ nguyên.
2. Runtime → Change runtime type → **Runtime Version2026.07**, **GPU A100**, High RAM nếu có. Chọn2026.04 nếu2026.07 không có và xác nhận Python3.12.
3. Sau connect kiểm tra GPU80GB. Notebook yêu cầu VRAM≥75GiB. A10040GB của phiên khác không đủ cơ sở để chạy cấu hình này.
4. Secrets: `WANDB_API_KEY`, tùy chọn `HF_TOKEN` Read, bật quyền notebook. Không đặt token vào CONFIG hoặc gửi token cho người khác.
5. Đọc cellCONFIG. Default một seed42, method hmora_base_author, `resume=True`, experiment mới `qwen2_author_base_seed42_v3`.
6. Giữ `numeric_mode="author_fp32"` cho lượt gần example_train.py nhất. Đây có thể chậm hơn BF16 của run cũ.
7. Run all. Lần đầu cell cài môi trường có thể yêu cầu **Restart session**; thực hiện rồi chạy lại từ CONFIG. Đừng chọn xóa runtime chỉ để restart Python.

Notebook tự cài Torch2.5.1 CUDA12.4, Transformers4.44.2, PEFT0.13.2, Accelerate0.34.2 và các pin trong CONFIG. Đây là stack Colab được chọn, không phải nguyên môi trường lịch sử tác giả. W&B0.27.0 nhận key dài mới.

## 4. Thứ tự các phần khi Run all

1. CONFIG, cài môi trường và tạo workdir riêng `/content/hmora_author_base`.
2. Các cell writefile dựng support code và toàn bộ TRACKING_CONFIG.
3. Clone repo vào `/content/hmora_author_source_71b45b63`, checkout detached commit và kiểm tra source lock. Cell in ACTUAL_AUTHOR_PACKAGE/ADAPTER.
4. Hiển thị toàn bộ file model.py của tác giả để học/đọc. Đây là file thật đã khóa, không một bản thay thế.
5. Chạy10tests tiny trong subprocess **CPU-only**. Có đối chiếu hàm train() thật, tokenizer dài1024 và formatter7benchmark. Không tải weights1.5B/FLAN ở bước test.
6. Kết nối Drive/HF/W&B, kiểm tra GPU. W&B project mới `hmora-author-base-reproduction`.
7. Khôi phục hoặc dựng FLAN index10M và benchmark. Cùng nguồn/revision/seed của run cũ giữ bank cố định; thứ tự tiêu thụ mẫu đổi sang DataLoader native.
8. Dựng RUN_CFG, tải model thật, chạy memory preflight. In native class, dtypes, learned-alpha count, LoRA scaling và actual trainables.
9. Cell11 chạy **một HMoRA gốc**. Đầu tiên có pretrained validation baseline vì adapter B=0. Sau đó training/validation/checkpoint/tracking và test cuối diễn ra tự động.
10. Cell12 so sánh test seed42 với paper và notebook01 nếu result cũ còn trên Drive. Cell13 xuất exposure_at_best.json và thống kê thời gian.

Nếu lỗi source hash/commit, không bỏ assert. Kiểm tra thư mục clone. Không sửa/reset repo thật để ép qua guard. Khi có package hmora của notebook khác còn trong memory, restart session trước.

## 5. FLAN và cache dùng lại

Repo tác giả chỉ kèm `dataset/example_data.parquet`: **7.192 dòng**, hai cột `source`/`target`, 1.327.403bytes. Đây là sample chạy thử. Theo lệnh README batch1×accum12, một epoch chỉ có599optimizer updates đầy đủ; đặt max_steps10000 không tự tạo thêm data/epoch. Notebook không dùng sample này để train chính.

Code cốt lõi, script train ví dụ, formatter/evaluator và generation demo có sẵn. Nhưng repo không chứa full10M đã lấy mẫu, danh sách original indices/seed sampling, toàn bộ benchmark subset indices, hoặc launch config/checkpoints cho từng run Table2. Vì vậy **có code để train HMoRA** không có nghĩa **clone rồi Run all sẽ tái lập chính xác điểm Table2**.

Cell5 ghi inventory/hash/sample metadata vào `author_release_audit.json` trên Drive. Xem thêm [audit kết quả và nguồn upstream](docs/AUTHOR_RUN_RESULTS.md).

Nguồn là `sordonia/flan-10k-flat` mà paper dẫn, chứa khoảng10,9M hàng. Không phải toàn bộ raw FLAN v2. Bốn quotas là5.250.000/3.150.000/1.040.000/560.000, sampling có hoàn lại. Original sampled indices tác giả không biết.

Backup chung ở `MyDrive/HMoRA_reproduction/datasets/`. Nếu đã có index80MB và benchmark, notebook khôi phục chúng. Cache Arrow/model cục bộ có thể tải lại trên VM mới. Bank/seed giữ nguyên nhưng DataLoader native dùng RNG chung, khác sampler RNG riêng của notebook01. Vì chưa train hết bank, prefix mẫu thực sự đã thấy có thể khác. So sánh01–02 không phải ablation chỉ thay implementation; dùng exposure log để đối chiếu thêm.

Mỗi mẫu đi vào train được ghi vào `train_examples.jsonl`, có optimizer step, microbatch cursor, batch position, source/task/template/split metadata, original index và sample hash. File chỉ flush các optimizer steps đã hoàn tất và được cắt về checkpoint khi resume. Nó cho phép đếm exposure thật tại best; file task_decisions chỉ là routing snapshots định kỳ.

## 6. Memory preflight

Trước run dài, preflight dùng batch4, pair length1024, task source1024 và task-auxiliary12×1000, dự trù hai Adam moments, backward khi đã có gradient của microbatch trước và representative LM/aux autograd queries khi tracking bật. Nó còn kiểm tra độ dài input validation/test rồi chạy synthetic evaluation ở shape lớn nhất, gồm bộ nhớ logits giữ lại giữa hai batch như evaluator native. Bước kiểm tra độ dài không chấm đáp án test. Không optimizer.step, không đổi weights; giữ RNG/modes và xóa gradients. Đây là kiểm tra synthetic theo shape lớn, không bảo đảm không bao giờ OOM khi diagnostic/kernel allocation thay đổi.

Nếu preflight OOM: **đừng chạy train**. Restart session để giải phóng traceback/model. Có hai lựa chọn kỹ thuật cần ghi thành run khác:

- `ce_mode="chunked_equivalent"`: target-only chunked CE đã có test loss/gradient, giảm bộ nhớ CE; khác cách thực thi native_full mặc định.
- `numeric_mode="author_bf16"`: chuyển **cả model lẫn trainables** sang BF16 như nhánh train.py tác giả, có autocast. Đây không phải FP32-master AMP. Adam states cũng theo dtype đó; không coi kết quả bit-equivalent FP32.

Đổi experiment_id trước khi chọn numerical mode khác. Không tự giảm microbatch, rút ngắn data, thay CGJS hoặc bật QLoRA rồi gọi đó là cùng run. Không bật backbone gradient checkpointing vì cache router chưa hỗ trợ replay.

## 7. Những gì đo trong cùng fine-tuning

- Loss LM/token/task auxiliary, true backward objective sum, LR, global gradient norm trước clip, throughput/timing, current allocated/reserved và cumulative peak VRAM.
- Routing entropy/marginal entropy, effective experts, utilization, dead/unselected experts, top1/top2/margin, prompt-vs-target routing và token/task branch disagreement.
- Task decisions và liên hệ task/mixture; fixed train probe có MI/AMI khi đủ số mẫu lặp từng nhãn. Không gọi đó là unseen-task generalization.
- LM–aux gradient cosine/norm ratio trên nhóm tensor đại diện, gồm alpha hybrid học được. Không lưu toàn bộ full-model gradient.
- Expert clean-output cosine/linear CKA/cancellation, effective rank/singular spectrum/BA norms. Norms này chưa nhân hệ số LoRA scaling; ghi rõ khi so bên ngoài.
- Task-input perturbations; ablation drop_second/renorm, uniform_selected, token_only/task_only trên probe nhỏ, không optimizer.step và không thêm training run.
- Calibration option NLL/Brier/ECE từ logits validation/test sẵn có.
- Full sample exposure và pretrained validation baseline để điều tra gap OpenBookQA.

Tất cả cùng một lượt train. Các probe/ablation thêm forward diagnostic nên tốn thời gian, không phải train lại model. Default cadence bảo toàn các loại phép đo nhưng giới hạn layer/token/probe như notebook01. Metadata ghi scope và các trường unavailable; không tạo số MI có nghĩa từ toàn singleton tasks.

Evaluator được trích và thực thi từ source đã khóa hash của tác giả; hook chỉ quan sát logits của chính các forward đó. Dùng số option cố định của native evaluator, macro accuracy cho MMLU/MMLU-Pro, không truncation. Nếu có label ngoài số option cố định, accuracy vẫn tính toàn bộ như native; calibration ghi số mẫu đủ điều kiện và số bị loại riêng.

Kiểm tra trên benchmark đã xuất của run01: input OpenBookQA dài nhất chỉ136tokens, MMLU-Pro dài nhất1521tokens sau wrapper. Bỏ giới hạn1024 giúp giữ đầy đủ các input MMLU-Pro dài; không giải thích riêng gap OpenBookQA vì OpenBookQA không bị cắt ở run cũ.

## 8. Checkpoint, resume và tắt máy

Kết quả mới:

```text
MyDrive/HMoRA_reproduction/qwen2_author_base_seed42_v3/
  notebook_config.json
  author_release_audit.json
  hmora_base_author/seed42/
    run_config.json
    environment.json
    baseline_validation.json
    history.jsonl
    train_examples.jsonl
    last.pointer.json
    best.pointer.json
    checkpoints/
    tracking/
    test/openbookqa.jsonl
    test/metrics.json
    author_export/
    result.json
  paper_comparison_seed42.csv
  exposure_at_best.json
```

Lưu checkpoint mỗi200steps, khi best cải thiện và kết thúc. Có optimizer/scheduler/RNG, epoch/cursor và epoch-start RNG để replay đúng DataLoader shuffle native. Giữ2latest+best, pointer chỉ commit sau file/hash hoàn chỉnh. In `CHECKPOINT_COMMITTED step=...` **sau khi ghi xong**.

Giữ nguyên code/config/numeric mode/seed/id/data revisions khi resume. Mất VM: runtime2026.07+A10080, mở đúng notebook, chạy lại từ CONFIG và mount Drive. Run01 checkpoint không tương thích native02 và bị tách experiment. Không gọi W&B Resuming là bằng chứng optimizer checkpoint đã khôi phục.

Chỉ đóng tab để Pro+ chạy nền sau checkpoint không tương đương dừng GPU. Nếu muốn dừng tiêu CU, chọn Disconnect and delete runtime. Khi DONE và các cell báo cáo xong thì có thể dừng GPU.

`author_export/adapter_model.safetensors` được **hàm save_pretrained thật của tác giả ghi bằng torch.save**, dù đuôi tên là safetensors. Không nạp file đó bằng safetensors.load_file. Checkpoint chính của notebook dùng safetensors thật + state riêng; export giữ native parameter keys/config để đối chiếu với generate.ipynb. Không cần upload weights để xem JSON/CSV/predictions.

## 9. Lịch training và thời gian dự kiến

Tối đa10.000 optimizer steps ×12 =120.000 lượt mẫu. Không train hết10M một epoch. Validation mỗi200;10lần liên tiếp không vượt best thì stop. Best chọn theo mean7, test sau selection. Cap dùng10000 theo paper thay điều kiện `>` có thể cho10001 ở public example. Dừng cuối epoch không tác động ở default10M vì cap nhỏ hơn một epoch rất nhiều.

Run cũ dùng BF16 và thuật toán expert khác đo~13,14giây/step. **Không thể lấy đó làm benchmark FP32/native mới.** Bảng dưới chỉ là các kịch bản số học trên A10080, chưa phải tốc độ đã đo:

| Giả sử thời gian/step | Train2.400steps | Train10.000steps |
|---|---:|---:|
| 15giây | 10giờ | 41,7giờ |
| 25giây | 16,7giờ | 69,4giờ |
| 40giây | 26,7giờ | 111,1giờ |

Cộng validation, test, tracking, ghi checkpoint, tải và reconnect. Nếu rate vẫn8,88CU/giờ thì chỉ train ở kịch bản15giây/step đã~370CU cho10k;25giây thì~617CU. Không cam kết ngân sách500CU đủ FP32. Early stopping có thể giảm nhưng không biết trước; không hứa lặp lại step2400 của run cũ.

Runner in ETA sau20/50steps và mỗi validation. Trước eval200, ETA chưa có validation timing; sau đó dùng số đo mới. ETA loại trừ test/ghi/extra future diagnostics và có thể đổi theo chiều dài batch. Hãy dựa vào rate đang hiển thị của **một** phiên, không dùng rate17,76 của hai phiên cũ. Không tự đổi cấu hình giữa run để ép ngân sách; có thể chủ động dừng sau checkpoint và resume lúc có CU.

## 10. Đọc kết quả đúng cách

Chỉ so **test** seed42 với test paper, không lấy best validation thay test. Một seed chưa đủ so trung bình5seeds hay kết luận lightweight/base vượt trội. Nếu OpenBookQA vẫn thấp, xem baseline_validation và full exposure; giữ các kết quả này làm failed/partial reproduction có truy vết. Không chọn thêm facts/prompt bằng test rồi công bố số tốt hơn như cùng protocol.

Nguồn: [repo khóa commit](https://github.com/LiaoMengqi/HMoRA/tree/71b45b63f58a7ca30d1ec834174eeca16587a694), [paper](https://openreview.net/forum?id=lTkHiXeuDl), [Colab runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html).

Trạng thái kiểm chứng bản15/11: toàn project73 tests đạt; mã trích độc lập từ notebook02 đạt10tests native, gồm forward/gradient có B khác0, nhiều optimizer updates không chia accumulation, **thực thi train() nguyên bản của tác giả và đối chiếu từng update**, tokenization dài1024, formatter7benchmarks, scorer thật tác giả, memory preflight không đổi weights/RNG, tracking không đổi weights, baseline RNG và interrupted resume. Báo cáo: `docs/upstream-full-tests.xml`, `docs/upstream-notebook-standalone-tests.xml`. Chưa train1.5B native FP32/BF16 thực tế trên GPU trong lúc soạn notebook; không bảo đảm accuracy64,16% hoặc mọi shape vừa80GB chỉ từ testCPU.
