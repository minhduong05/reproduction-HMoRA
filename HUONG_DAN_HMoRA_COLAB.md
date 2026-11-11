# Hướng dẫn chạy notebook HMoRA trên Google Colab Pro+

Notebook: [01_HMoRA_Paper_Reproduction_Colab.ipynb](01_HMoRA_Paper_Reproduction_Colab.ipynb).
Ngày đối chiếu nguồn: **08/11/2026**. Giải thích và cấu hình viết cho thí nghiệm Qwen2-1.5B trong paper ICLR 2025.

## 1. Notebook tái lập điều gì?

Mặc định chạy **HMoRA w/o lightweight** và **HMoRA w lightweight**, mỗi phương pháp **chỉ một seed 42**, tổng cộng **2 runs**. Cấu hình này báo cáo trực tiếp kết quả từng seed. Notebook chứa đủ mã nguồn để đọc và chạy độc lập; không cần upload thư mục `hmora/` của project này. Các cell `%%writefile` tạo mã ngay trong máy Colab.

Paper báo trung bình 5 lần, còn notebook hiện tại báo trực tiếp score seed 42, **không tính mean/std qua seeds**. Vẫn giữ macro accuracy theo subject, mean 7 benchmark trong từng run và cách chọn best validation checkpoint; đó là các metric khác với trung bình nhiều training seeds. So sánh với số paper chỉ là tham khảo, chưa đo biến thiên do seed.

Notebook bắt đầu từ **pretrained base `Qwen/Qwen2-1.5B`**, khởi tạo mới adapter, router và task encoder cho từng run. Đây là fine-tuning từ đầu một thí nghiệm HMoRA, không phải pretrain ngẫu nhiên toàn bộ LLM. Không chọn bản `Instruct`, không dùng checkpoint HMoRA đã fine-tune, không dùng QLoRA để gọi là protocol paper.

**Tracking được thu ngay trong cùng lượt fine-tuning.** Cell **8.4 TRACKING** chứa `TRACKING_CONFIG` và mã đo. Runner gọi nó tự động khi train. Mỗi phương pháp/seed vẫn là một run như kế hoạch paper; việc thêm tracking không tạo thêm run huấn luyện.

Nguồn dữ liệu chính là **toàn bộ public FLAN population**, không phải parquet mẫu trong GitHub. Từ đó notebook dựng một population 10.000.000 mẫu đúng tỷ lệ paper. Lịch paper vẫn là tối đa 10.000 optimizer steps, batch hiệu dụng 12: tối đa khoảng 120.000 lượt mẫu/run. Train hết một epoch 10M sẽ là thí nghiệm khác.

**Giới hạn cần biết:** paper không công bố indices 10M, indices benchmark, seed list và toàn bộ config cuối. Code public còn khác paper ở một số phép tính và siêu tham số. Vì vậy notebook là một tái dựng có truy vết; không thể bảo đảm trước rằng accuracy bằng từng chữ số trong paper. Nó giúp đo khoảng cách một cách có kiểm soát, không tạo số liệu giả để khớp bảng.

## 2. Chuẩn bị tài khoản, GPU và dung lượng

| Cần gì? | Dùng để làm gì? | Bắt buộc? |
|---|---|---|
| Google Colab Pro+ và compute units | GPU, RAM, thời gian chạy | Có cho cách chạy này |
| Google Drive còn dung lượng | Index dữ liệu, benchmark, checkpoint, optimizer, kết quả | Có theo cấu hình mặc định |
| W&B account, API key | Theo dõi quá trình train | Có nếu bật W&B online, mặc định bật |
| Hugging Face account/token quyền read | Tải model/dataset khi cần xác thực hoặc gặp giới hạn truy cập | Thường không cần cho các nguồn public này |
| OpenAI/Anthropic API key | Không được dùng trong pipeline | Không |

Trong Colab chọn **Runtime → Change runtime type → GPU**, ưu tiên **A100** có hỗ trợ BF16, bật **High RAM** nếu được cấp. Paper dùng A40, nên thời gian/VRAM đo trên Colab không so tuyệt đối với Figure 2(c). Không có benchmark bộ nhớ 1.5B thực trên Colab được thực hiện khi giao notebook; không cam kết mọi cấu hình vừa mọi GPU.

Theo [FAQ chính thức Colab](https://research.google.com/colaboratory/faq.html), loại GPU và giới hạn tài nguyên thay đổi theo khả dụng; Pro+ hỗ trợ code liên tục tới 24 giờ khi còn đủ compute units. Đây không phải bảo đảm một run sẽ hoàn thành trong một session. Notebook hỗ trợ resume để xử lý ngắt runtime.

Dự trù **nhiều chục GB đĩa cục bộ** cho parquet/Arrow/model cache. Chỉ riêng download FLAN có nhiều shard; Arrow giải nén có thể lớn hơn file tải. Cell kết nối hiển thị disk free, GPU và VRAM thực. Dữ liệu không được nạp thành 10M Python dictionaries trong RAM.

Drive lưu chỉ mục FLAN khoảng **80 MB** cho 10M số int64, benchmark nhỏ và checkpoint. Với HMoRA gốc khoảng 97,4M trainables FP32, riêng weights khoảng 390 MB; weights + hai Adam moments vào khoảng **1,17 GB/checkpoint**, chưa tính metadata/tokenizer và overhead. Runner giữ hai checkpoint gần nhất cộng best, có thể cần chỗ tạm khi đang ghi checkpoint tiếp theo. Kế hoạch hiện tại **hai methods × một seed** cần dự trù vài GB cho checkpoint, cộng logs/index/benchmark và chỗ trống cho file đang ghi; không còn kế hoạch mặc định năm seeds. Full FT lớn hơn đáng kể và mặc định không bật.

## 3. Lưu API key an toàn

1. Tạo W&B account tại [Weights & Biases](https://wandb.ai/).
2. Lấy API key tại [W&B authorize](https://wandb.ai/authorize).
3. Trong Colab, mở biểu tượng **Secrets** hình chìa khóa ở thanh trái.
4. Tạo secret tên **`WANDB_API_KEY`**, điền key và cho notebook quyền đọc secret.
5. Với Hugging Face: đăng nhập → mở [Settings → Access Tokens](https://huggingface.co/settings/tokens) → **Create new token / New token** → chọn loại **Read** → đặt tên tùy ý, ví dụ `hmora-colab` → tạo và copy toàn bộ token `hf_...`. Trong Colab thêm secret tên chính xác **`HF_TOKEN`**, dán token vào cột Giá trị và bật **Quyền truy cập vào sổ tay**. Không cần quyền Write hay Inference Providers. Xem [tài liệu token chính thức](https://huggingface.co/docs/hub/security-tokens).
6. Nếu dùng W&B team, đặt `CONFIG["wandb"]["entity"]` thành team/user tương ứng trước khi chạy.

Notebook cũng đọc biến môi trường cùng tên. Khi thiếu W&B key, nó cho nhập ẩn bằng `getpass`; không in key ra output. Không dán key trực tiếp vào CONFIG hay commit lên GitHub.

Tên token đặt trên website Hugging Face (`hmora-colab`) là nhãn tùy chọn; tên secret trong Colab bắt buộc là `HF_TOKEN`. Tương tự, secret W&B phải là `WANDB_API_KEY`, không có khoảng trắng. Bật quyền truy cập cho cả hai dòng.

Notebook tự tải **pretrained base `Qwen/Qwen2-1.5B`** cùng revision đã khóa: phần 13 tải tokenizer/config, phần 14 tải weights khi bắt đầu run. Bạn không cần download model thủ công, upload weights, dùng bản Instruct, mua Hugging Face Pro hoặc gọi API inference. Đây là model public nên HF token thường không bắt buộc; phần 10 sẽ đăng nhập nếu bạn đã thêm token.

**Tương thích key W&B mới:** notebook hiện khóa `wandb==0.27.0`, `protobuf==6.33.5`. Bản SDK 0.19.11 trước đó giới hạn độ dài key và có thể từ chối key dài kiểu `wandb_v...`. Nếu bạn đã upload bản notebook cũ nhưng chưa train, hãy upload lại file hiện tại; hoặc sửa hai mục trong `CONFIG["packages"]` thành `"wandb": "0.27.0"`, `"protobuf": "6.33.5"`, chạy lại cell cài môi trường rồi restart session nếu cell yêu cầu. Đây là thay đổi thư viện logging, không đổi siêu tham số HMoRA.

W&B nhận metrics, config và metadata run. Dataset và checkpoint không tự upload lên W&B; checkpoint ở Drive. Bạn vẫn cần quản lý quyền riêng tư của W&B project theo nhu cầu của mình.

## 4. Mở notebook và chạy lần đầu

1. Mở [Google Colab](https://colab.research.google.com/), chọn **File → Upload notebook**, chọn file `.ipynb` đi kèm.
2. Chọn **Save a copy in Drive** để giữ notebook.
3. Chọn **Runtime → Change runtime type → Runtime Version = 2026.07**, GPU **A100**, High RAM nếu có, rồi Save/kết nối lại. Theo [FAQ runtime chính thức](https://research.google.com/colaboratory/runtime-version-faq.html), 2026.07 dùng **Python 3.12.13**, tương thích stack notebook; Latest/2026.10 dùng Python 3.13 nên bị cell cài đặt chặn. Nếu không thấy mục Runtime Version, khi đã kết nối mở **Tools → Command palette → Change runtime version**, chọn 2026.07. Có thể dùng 2026.04 (Python 3.12) nếu 2026.07 không hiển thị. Kiểm tra lại runtime version khi tạo phiên mới.
4. Đọc phần 1-2 của notebook. Mọi cấu hình thí nghiệm nằm trong **một cell `CONFIG`**.
5. Giữ `methods=["hmora_base", "hmora_light"]`, **`seeds=[42]`**, `max_runs_per_session=2`, `data.rows=10_000_000` cho kế hoạch hiện tại.
6. Chạy cell cài môi trường. Stack khóa Python **3.10-3.12**, Torch 2.5.1 CUDA 12.4, Transformers 4.44.2 và các package ghi trong CONFIG. Đây là stack vận hành được chọn, không phải nguyên toàn bộ môi trường tác giả.
7. Nếu cell báo cần restart, chọn **Runtime → Restart session** rồi chạy lại từ CONFIG. Không tiếp tục dùng module đã import trước khi pip đổi phiên bản.
8. Chạy các cell `%%writefile`, gồm cell **8.4 TRACKING**. Nếu muốn chỉnh chi phí đo, sửa `TRACKING_CONFIG` ngay đầu cell đó **trước run đầu**, rồi chạy cell kiểm thử offline. Các test không tải weights 1.5B hay FLAN.
9. Cell parity upstream là tùy chọn, mặc định bỏ qua. Bật `run_upstream_parity=True` nếu muốn đối chiếu trực tiếp code tác giả đã khóa commit.
10. Chạy cell kết nối Drive, chấp nhận quyền mount Drive của Google, đăng nhập W&B.
11. Chạy phần chuẩn bị FLAN, audit task names nếu muốn, rồi chuẩn bị benchmark.
12. Chạy cell xây run configs, kiểm tra parameter counts. Cuối cùng chạy **cell train ở phần 14**.
13. Một lần **Run all** sẽ tự chạy tuần tự Base seed42 → Lightweight seed42, rồi phần 15 xuất kết quả. Nếu runtime bị ngắt, mở lại và chạy lại để tiếp tục từ checkpoint; run đã hoàn thành được bỏ qua.

`max_runs_per_session=2` cho phép cell train thực hiện đủ hai runs trong một lần gọi. **Không chạy seed 43–46.** Đây là hai phương pháp độc lập dùng cùng seed 42, không phải model của run sau tiếp tục train từ model run trước. Giới hạn thời lượng Colab vẫn có thể làm phiên kết thúc trước khi xong; notebook hỗ trợ resume.

Tối đa cho cả hai runs là **20.000 optimizer steps**, **100 vòng validation** và **21.896 lượt câu test**. Early stopping có thể giảm thời gian. Dữ liệu, model, siêu tham số và tracking vẫn giữ như trước; chỉ giảm số lần lặp theo seed và cho phép chạy đủ hai phương pháp sau một lần bấm.

### Dự trù 500 CU cho kế hoạch seed 42

Notebook chưa có benchmark tốc độ thực tế trên A100/H100. Các con số sau là **kịch bản giả định để lập ngân sách**, không phải thời gian đã đo hoặc khoảng được bảo đảm. Dùng lại giả định trao đổi: A100 trung bình 8–12 giờ/run, H100 5–8 giờ/run, gồm train/validation/tracking/checkpoint nhưng chưa gồm chuẩn bị dữ liệu và khởi động lại.

| GPU | Hai runs seed42: giờ giả định | CU/giờ tham khảo | CU giả định cho hai runs |
|---|---:|---:|---:|
| A100 40GB | 16–24 giờ | 5,37 | 86–129 |
| A100 80GB | 16–24 giờ | 7,52 | 120–180 |
| H100 80GB | 10–16 giờ | 18,05 | 180–289 |

CU/giờ là số đo công khai ngày 19/12/2025, không phải bảng giá được Google bảo đảm cho tài khoản hiện tại; kiểm tra rate đang hiển thị trong Colab. [Nguồn đo trực tiếp](https://zenn.dev/headwaters/articles/d89b13b62af49f).

Theo đúng các giả định trên, hai runs nằm trong 500 CU; thời gian thực có thể ngoài khoảng. Nếu giữ 100 CU dự phòng, phần hai runs có thể dùng tối đa khoảng **74,5 giờ A100 40GB**, **53,2 giờ A100 80GB**, hoặc **22,2 giờ H100** theo các rate đó. Đo thời gian trọn vòng trong 1000 bước đầu của chính run đang chạy, không tạo run thử riêng, để cập nhật dự toán. Không ngoại suy chỉ từ `time/train_step_seconds` vì nó chưa bao gồm toàn bộ validation/checkpoint/probe.

## 5. Các cấu hình quan trọng và căn cứ từ paper

| Hạng mục | Giá trị mặc định | Căn cứ |
|---|---|---|
| Backbone | Qwen/Qwen2-1.5B base | Section 4 |
| Rank / experts / routing | 8 / 8 / top-2 | Sections 4.1-4.2 |
| Projection modules | q, k, v, o, gate, up, down | Section 4.1 |
| Hierarchy | ε=4, μ=-2 | Section 4.2 |
| Router thresholds | βlow=.2, βhigh=.8 | Section 4.2 / Appendix B |
| CGJS | γb=1, γc=.4, λ=.003 | Sections 4.1-4.2 |
| LR / warmup | 2e-5 / 500 optimizer steps | E.3 |
| Dropout / label smoothing | .1 / .1 | E.3 |
| Source / target | 1024 / 512 tokens | E.3 |
| Effective batch | 12 | E.3 |
| Microbatch × accumulation | 4 × 3 | E.6 nêu trực tiếp khi đo lightweight |
| Task encoder | 1 layer, 16 heads, FFN=2d | E.3 |
| Max updates / validation | 10.000 / mỗi 200 | Section 4 |
| Early stopping | 10 lần validation không tăng mean 7 metrics | Section 4 |
| Replications paper | 5 lần mỗi phương pháp | Section 4; notebook hiện chỉ 1 lần, seed 42 theo ngân sách |
| Lightweight B LR | ηB=2 → B LR 4e-5 sau warmup | Section 4.2 / Table 10 |

Paper thử γc ∈ {0,.2,.4,.6,.8}, với .4 tốt hơn trong E.4; E.5 thử các kiểu hierarchy; E.6 thử ηB ∈ {1.2,1.4,1.6,1.8,2}. Tác giả còn nói tune baselines nhưng không công bố đầy đủ search space/best configs. Không có căn cứ để tự coi mọi giá trị mặc định của notebook là siêu tham số tác giả đã lựa chọn.

**Các lựa chọn tái dựng:** seed 42, sampling với hoàn lại, chỉ số benchmark, AdamW weight decay=.01/betas/epsilon, gradient clipping=1, constant schedule sau warmup, precision/storage dtype và một số chi tiết prompt/position. Notebook ghi rõ nguồn/khác biệt. Nếu tác giả cung cấp config cuối khác, tạo experiment mới để kiểm chứng.

Paper E.5 có đoạn kết ghi ε=0, μ=-2 trái với hàng tốt nhất trong Table 9; notebook theo **Section 4.2 và Table 9: ε=4, μ=-2**. Không sửa sang lỗi đánh máy đó.

## 6. FLAN: tải ở đâu, có thật sự đủ 10M không?

Nguồn paper trỏ tới [sordonia/flan-10k-flat](https://huggingface.co/datasets/sordonia/flan-10k-flat). Tên repo có “10k” nhưng population public khoảng **10,9 triệu hàng**. Notebook tải đủ nguồn, không lấy sample của GitHub. Model và data đều khóa commit cụ thể trong CONFIG.

Mixture theo Table 5:

| Mixture | task_source public | Số mẫu được chọn |
|---|---|---:|
| T0-SF | P3 | 5.250.000 |
| Muffin | Flan2021 | 3.150.000 |
| SNI | NIv2 | 1.040.000 |
| CoT | CoT | 560.000 |
| Tổng | | 10.000.000 |

Để tiết kiệm disk và giữ truy vết, notebook lưu **10M chỉ số** vào population Arrow thay vì xuất một JSONL chép lại toàn văn. Mỗi `__getitem__` vẫn trả về source/target thật. Đây không phải giảm số mẫu xuống 120k hay chỉ giữ sample demo.

Sampling có hoàn lại theo từng mixture, nên có hàng lặp; không gọi đây là 10M unique examples. Đây là chính sách tái dựng vì không có danh sách tác giả. Tất cả methods/seeds dùng **cùng một chỉ mục**. Seed dataset và seed benchmark độc lập với training seed.

File `flan.index.json` ghi revision, fingerprint nguồn, population row count, seed, quotas, pool counts, phương pháp sampling và SHA256 chỉ mục. `sample_indices.npy` giữ toàn bộ chỉ số. Cả hai được copy sang Drive; Arrow cache lớn giữ ở đĩa local. Sau khi mất VM, notebook khôi phục index từ Drive rồi tải lại population theo đúng revision nếu cache đã mất.

`split_train_only=False` giữ metadata như nguồn public mà paper dẫn, không có nghĩa đã loại mọi dữ liệu đánh giá. Bật `audit_task_names` chỉ báo dấu hiệu qua tên task của nguồn; nó không phải contamination audit toàn diện. Không tự lọc khác protocol mà vẫn gọi là tái lập nguyên bản.

## 7. Benchmark, metric và chọn checkpoint

| Benchmark | Validation | Test dùng báo cáo | Metric |
|---|---:|---:|---|
| MMLU | 300 | 2000 | Macro accuracy theo subject |
| MMLU-Pro | 70 | 2000 | Macro accuracy theo category |
| ARC-Challenge | 299 | 1172 | Accuracy |
| ARC-Easy | 570 | 2376 | Accuracy |
| OpenBookQA | 500 | 500 | Accuracy |
| SWAG | 300 | 2000 | Accuracy |
| CommonsenseQA | 300 | 900 | Accuracy |

Counts theo Table 7. Mỗi vòng validation có **2.339 câu**, test có **10.948 câu**. Chọn checkpoint bằng trung bình của **7 metrics**, không phải accuracy gộp 2.339 câu. Với MMLU/MMLU-Pro, tính macro trên subjects/categories hiện diện trong subset.

SWAG và CommonsenseQA dùng hai phần không giao nhau từ validation public có nhãn, vì test gốc không có nhãn cần chấm. Manifest lưu indices, revision và SHA256 để kiểm tra. Không lấy lại subset theo training seed.

Evaluation theo public evaluator: zero-shot, so logits token A-J tương ứng options, không generate rồi dò đáp án, không thay bằng harness mặc định khác prompt. SWAG có **4 options**, CommonsenseQA **5** theo code/dữ liệu; Table 6 in ngược hai con số này.

Mặc định `paper` giới hạn evaluation input 1024 tokens và dùng số options thực của từng hàng; đây là quyết định tái dựng vì paper không nói đủ. Nhánh `official` giữ public evaluator không truncate và số options cố định mỗi benchmark. Không bỏ qua khác biệt này khi phân tích delta accuracy.

Các file test được chuẩn bị sẵn để cố định subsets, nhưng **không được dùng lấy metric để chọn checkpoint hoặc hyperparameters**. Test chỉ được runner chấm khi train/early stop hoàn thành và đã nạp best validation checkpoint.

## 8. Theo dõi W&B

Các runs vào project mặc định `hmora-paper-reproduction`, group theo `experiment_id`. Tên run gồm method và seed. Run ID lưu trong Drive ở `wandb_run_id.txt`; khi resume, dùng lại ID đó.

Các biểu đồ chính:

- `train/lm_loss`, `train/token_aux`, `train/task_aux`, `train/total_loss`.
- `train/grad_norm`, `train/lr_min`, `train/lr_max`.
- `validation/<benchmark>` và `validation/average_accuracy`.
- `time/train_step_seconds`, `time/validation_seconds`, `time/training_seconds`.
- `memory/peak_allocated_gib`, `train/examples_seen`, `train/target_tokens`.

`global_step` là **optimizer step**, không phải microbatch. History local ghi từng step; W&B log mỗi `log_every`, mỗi validation và mỗi mốc tracking. Sau khi test xong, test metrics ở run summary.

### Cell 8.4 TRACKING: đo trong khi train, không fine-tune lần thứ hai

| Thông tin được thu | Tần suất mặc định | GPU dùng thêm thế nào? |
|---|---|---|
| Entropy token/task/hybrid trước top-k; gate sau top-k; prompt/target; xác suất và tần suất expert/cặp expert | Mỗi 50 updates và các bước 1,2,5,10,20 | Đọc tensor của forward đang train, tính thống kê; không thêm model forward |
| Metadata mixture/task, sample hashes, cặp expert của task router | Cùng mốc routing | Metadata không đưa vào input hay loss; lưu theo scheduled batches |
| Norm gradient trước clipping theo A/B/token router/task router/task encoder; relative update trên tensor đại diện | Cùng mốc routing | Đọc gradient/parameter đang có |
| Norm và cosine giữa gradient LM với gradient auxiliary đã nhân λ | Mỗi 500 updates, thêm bước 1 và 10 | `autograd.grad` trên graph đang dùng; có thêm backward phục vụ đo, không ghi đè `.grad` |
| Độ giống output expert, linear CKA, cancellation của tổng đóng góp | Mỗi 1000 updates | Tính lại các projection nhỏ trên tối đa 32 token hợp lệ; không chạy lại toàn decoder |
| NLL probe cố định, routing stability, MI/adjusted MI theo mixture/task và task-input sensitivity | Bước 0 và mỗi 1000 updates; thêm mốc ablation và kết thúc | Forward ngắn trên 32 ví dụ train cố định; không optimizer step |
| Effective rank và singular values của B@A | Mỗi 2000 updates và kết thúc | QR/SVD qua lõi rank nhỏ; không dựng full B@A |
| Bỏ expert thứ hai có/không renormalize, uniform selected gate, token-only/task-only ở router hybrid | Mỗi 2000 updates | Forward ngắn, giới hạn 2 router và 8 probe examples; không cập nhật weights |
| Option NLL, Brier, ECE, confidence cho validation | Cùng lượt validation có sẵn | Tính từ logits đã lấy; không thêm forward validation |

Tất cả được thực hiện **ngay trong lúc lượt fine-tuning đang chạy**. Các forward/gradient diagnostic đọc model đang ở GPU, không load model thứ hai và không train lại. Vì vẫn có phép tính bổ sung nên có overhead; notebook log thời gian để bạn đo trên GPU thực. Không có con số overhead A100/1.5B đã được xác nhận khi giao bản này.

Tracker chọn một số layer/module đại diện để hạn chế chi phí; xem chính xác `layers`, `router_modules`, `expert_layers`, `expert_modules`. Gradient conflict dùng tối đa `gradient_max_tensors=10` tensor đại diện, không phải vector gradient toàn bộ 97M trainables. Tên tensor thật được lưu trong metadata.

Muốn giảm chi phí, trước run đầu có thể đặt `gradient_every=0`, `expert_every=0`, `rank_every=0`, `probe_every=0`, `ablation_every=0` để tắt từng loại. Gradient/routing còn có `gradient_steps`/`early_steps` riêng; đặt danh sách rỗng nếu muốn tắt cả các mốc sớm. `baseline_probe=False` tắt probe ban đầu. Giữ ít nhất routing mỗi 50–100 bước nếu mục tiêu là phân tích diễn biến. Không sửa cấu hình tracking giữa một run đang resume vì config là một phần checkpoint.

Probe là ví dụ **TRAIN** cố định, được deduplicate source/target và ưu tiên cân bằng mixture khi đủ nguồn. Đây là phép đo cơ chế trên population đã thấy, không phải bằng chứng unseen-task generalization hay held-out accuracy. MI chỉ xuất khi có ít nhất hai labels, mỗi label có ít nhất hai mẫu. Các task singleton bị loại khỏi phép tính đó; trường `available=False` ghi rõ thiếu support.

Entropy routing tổng hợp các microbatch của mốc đo; token auxiliary trong training vẫn được tính trên từng microbatch như protocol gốc. Không dùng entropy gộp để thay cho loss thực. Task-input variants chỉ đo thay đổi phân phối task router; `drop_first_line` có thể làm mất nội dung nên không mặc định được coi là paraphrase giữ nguyên nghĩa. Ablation ghi riêng `drop_second` và `drop_second_renorm` để không trộn hiệu ứng giảm tổng gate mass với hiệu ứng chọn expert.

Tracker giữ lại Python/NumPy/Torch/CUDA RNG và trạng thái train/eval khi chạy probe, không thay hyperparameters/loss/optimizer và không đọc benchmark test trong lúc train. Trạng thái probe và bộ đếm dữ liệu được lưu cùng optimizer checkpoint để tiếp tục sau gián đoạn. Probe trên train không được dùng chọn best checkpoint: tiêu chí vẫn là mean 7 validation metrics.

Trong W&B, tìm các prefix:

- `tracking/routing_mean/`: xu hướng routing tổng hợp; ví dụ `gate_all/mean_entropy`.
- `tracking/routing/layer_.../`: chi tiết một layer/module và loại phân phối.
- `tracking/branch_disagreement/`: JS divergence giữa token và task distributions.
- `tracking/gradient/`: norm, tỷ lệ weighted-aux/LM và cosine trên tensor đại diện.
- `tracking/experts/`, `tracking/rank/`: cosine/CKA/cancellation và effective rank của các module đã chọn.
- `tracking/train_gradient_norm_preclip/`, `tracking/parameter_norm/`: diễn biến từng nhóm.
- `tracking/probe/`: TRAIN probe NLL, số cặp expert hiệu dụng, switch fraction và mixture AMI.
- `tracking/task_variants/`, `tracking/ablation/`: sensitivity và delta NLL do can thiệp.
- `tracking/data/examples_seen/`: số lượt mẫu thật theo mixture, không phải số unique rows.
- `validation/<benchmark>/option_nll`, `brier`, `ece`: confidence từ lượt validation hiện có.
- `time/tracking_*`: chi phí tracking đo được. `time/train_step_seconds` đã bao gồm hooks/gradient đọc trong training step; không diễn giải nó là tốc độ không tracking.

Các số có thể không xuất hiện ở bước đầu: B=0 làm LM gradient tới A/router ban đầu bằng 0; tỷ lệ/cosine có mẫu số 0 được lưu `null`, không ép thành một số hữu hạn. Tương tự CKA/cosine với expert có output 0 phải được đọc cùng `zero_output_experts`.

Mở file chi tiết trên Drive nếu cần phân tích offline: `routing.jsonl`, `task_decisions.jsonl`, `gradient_conflict.jsonl`, `updates.jsonl`, `experts.jsonl`, `ranks.jsonl`, `probe_history.jsonl`, `task_probe.jsonl`, `task_variants.jsonl`, `ablations.jsonl`. Có `probe.json` và `metadata.json` để truy vết. Tracker gom writes theo file ở mỗi mốc đo, không mở Drive file cho từng token. Phần 15.1 vẽ thêm `tracking_curves.png` chỉ từ log bằng CPU, không train/model forward.

Resume sau crash có thể khiến W&B còn điểm đã log sau checkpoint cuối, rồi xuất hiện điểm chạy lại cùng `global_step`. History local được cắt về checkpoint trước khi tiếp tục; dùng history/result local để tổng hợp chính thức. Không nhầm W&B history đơn lẻ với checkpoint đã lưu đủ.

Nếu muốn train offline, đặt `wandb.mode="offline"` **trước run đầu tiên** hoặc tắt `enabled`. Không đổi mode/config của run đang resume. Với offline, log ở thư mục local `wandb/`; hãy copy thư mục đó lên Drive trước khi runtime mất và dùng `wandb sync` khi có kết nối. Đường offline này không phải chế độ mặc định được dùng cho online resume.

## 9. Chạy nền khi tắt máy và resume sau khi Colab ngắt

### 9.1 Colab Pro+: chạy khi đóng trình duyệt hoặc tắt máy

**Có thể để lượt train đang hoạt động tiếp tục trên máy chủ Colab khi tắt máy cá nhân.** Pro+ có Background execution; phản hồi trong repository Google Colab xác nhận tính năng này được bật sẵn trên Pro+ runtimes khi còn compute units, nên có thể không có checkbox riêng. [Xác nhận của Google Colab](https://github.com/googlecolab/colabtools/issues/4874).

Theo [FAQ chính thức](https://research.google.com/colaboratory/faq.html), Pro+ hỗ trợ code liên tục **tới 24 giờ** khi đủ CU. Đây là giới hạn phiên, không phải 24 giờ mới bắt đầu khi đóng trình duyệt; việc tắt máy không kéo dài thời lượng runtime. Hết CU, lỗi chương trình hoặc runtime bị thu hồi vẫn có thể làm train dừng.

Cách dùng với notebook này:

1. Đăng nhập đúng tài khoản có Pro+, chọn GPU runtime, kiểm tra còn CU.
2. Dùng bản notebook mới với `seeds=[42]`, `max_runs_per_session=2`, cấp quyền Drive và hoàn tất đăng nhập W&B/Hugging Face nếu có. Thực hiện restart cài thư viện nếu được yêu cầu.
3. Chạy từ trên xuống và **đợi cell train phần 14 thực sự chạy**, có dòng `START hmora_base seed=42` hoặc run đang resume, `global_step` tăng và W&B nhận log. Không rời máy khi notebook còn chờ nhập API key, quyền Drive hoặc restart.
4. Khi cell train đã hoạt động, có thể đóng tab và tắt máy cá nhân. Cell này chứa cả hai runs nên sẽ tự chuyển Base seed42 → Lightweight seed42 nếu runtime còn chạy và không có lỗi. Không bấm Stop, Restart, Disconnect and delete runtime nếu mục tiêu là để train tiếp.
5. Có thể dùng điện thoại hoặc máy khác mở W&B để theo dõi số bước/thời điểm log mới. Máy tính cá nhân không cần chạy W&B client; SDK gửi metrics từ VM Colab. Đóng trình duyệt không làm ngừng tiêu hao CU của runtime còn hoạt động.

Logs và checkpoint vẫn được ghi vào Drive theo cấu hình mặc định. Nếu mở lại notebook thấy cell train còn chạy, kết nối lại để xem; không bấm Run all lần nữa trên cùng lượt train đang hoạt động. Nếu runtime đã kết thúc, thực hiện phần resume bên dưới. Không cần thêm script tự click/giữ kết nối hoặc chương trình chạy nền trên laptop.

### 9.2 Resume sau khi runtime đã kết thúc

1. Mở lại notebook, chọn GPU runtime.
2. Giữ **đúng `experiment_id`, methods, training seed, hyperparameters, paths và versions**.
3. Chạy lại CONFIG, cài môi trường nếu cần, các cell `%%writefile`, kết nối Drive.
4. Chạy các cell chuẩn bị FLAN/benchmark để khôi phục artifacts và local cache.
5. Chạy lại cell tạo run configs và cell train.

Runner đọc `last.pointer.json`, xác minh checksum checkpoint và khôi phục weights, optimizer, scheduler, RNG, epoch và sampler cursor. Không phải chỉ load adapter rồi bắt đầu optimizer mới. Cursor giúp nhảy thẳng tới batch chưa xử lý, không tokenize lại toàn bộ dữ liệu đã train.

Mặc định lưu mỗi **200 optimizer steps**, nên khi ngắt có thể mất tối đa phần chưa lưu kể từ checkpoint gần nhất. Đổi `save_every` trước run đầu nếu muốn lưu thường hơn; việc ghi file lớn lên Drive có overhead. Không bảo đảm lưu được trạng thái đúng thời điểm runtime bị thu hồi.

Checkpoint được ghi vào staging `.incomplete`, có `COMPLETE.json` chứa checksums, sau đó mới công bố pointer. Không resume staging thiếu file. Giữ hai checkpoint gần nhất cộng best; checkpoint mới ghi dở không thay pointer cũ. Nếu Drive hết chỗ, cần giải quyết dung lượng trước rồi resume; không tiếp tục từ file bị cắt.

Đã kiểm thử **exact tensor equality trên tiny CPU** giữa run ngắt/resume và run liên tục. Không cam kết bit-for-bit trên CUDA vì kernel/scatter và phần cứng có thể không deterministic hoàn toàn.

Nếu muốn đổi LR, batch, precision, prompt, semantics hay kiến trúc, tạo **`experiment_id` mới**. Không kéo optimizer state cũ sang thí nghiệm khác. Run đã có `result.json` được bỏ qua khi gọi cell train tiếp; muốn chạy lại từ đầu hãy dùng ID mới.

## 10. Bốn thiết kế lightweight và cách chạy ablation

| Thiết kế | Thay đổi | Variant trong CONFIG |
|---|---|---|
| Single LoRA | o_proj/down_proj chỉ còn một LoRA rank 8 | `single_lora_only` |
| Router Sharing | Q/K/V dùng chung router; up/gate dùng chung router, riêng theo decoder layer | `router_sharing_only` |
| Hydra LoRA | Chia A giữa experts của cùng projection, giữ B riêng | `hydra_only` |
| LoRA+ | LR của B nhân ηB, A/router/task encoder không nhân | `hydra_plus_1.2` ... `hydra_plus_2.0` |
| All | Kết hợp bốn ý, ηB=2 | `hmora_light` |

Appendix C có ba tiểu mục vì gộp **Hydra LoRA+**. Vì vậy cần phân biệt bốn ý, nhưng paper không có hàng riêng “LoRA+ only” trong Table 10. Notebook có `loraplus_only_extra` để học thêm, không có số paper tương ứng.

Các hàng ablation được xây độc lập từ Base, **không cộng dồn** theo thứ tự dòng. Để chạy Table 10, đặt `methods` thành:

```python
["hmora_base", "router_sharing_only", "single_lora_only", "hydra_only",
 "hydra_plus_1.2", "hydra_plus_1.4", "hydra_plus_1.6",
 "hydra_plus_1.8", "hydra_plus_2.0", "hmora_light"]
```

Với ngân sách hiện tại, mọi biến thể nếu được bật đều dùng một seed 42. Các số Table 10 vẫn là mean paper, không phải mean notebook. Giữ nguyên configs của methods đã hoàn thành khi thêm methods mới; số runs/session giới hạn ở 2 nên muốn chạy thêm variants cần điều chỉnh lịch thực hiện có chủ đích.

Để mở rộng Table 2, thêm `full_ft`, `lora_r8`, `lora_r64`, `molora`, `mixlora`, `hydralora`. Đây là **baseline architecture reconstructions theo E.2**, chưa tái hiện search space và best configurations chưa công bố của tác giả. Không báo là exact reproduction các best baseline chỉ vì chạy cùng framework.

## 11. Đọc kết quả và đối chiếu paper

Phần 15 tạo:

- `per_seed_results.csv`: kết quả thật seed 42 của từng phương pháp, best step và TP.
- `paper_comparison.csv`: `observed_percent` của seed42, `paper_five_seed_mean_percent` tham khảo và delta điểm phần trăm; không có std hoặc mean giữa seeds.
- `learning_curves.png`: loss và validation từ logs thực tế.

Mốc Table 2:

| Phương pháp | TP paper | Mean 7 benchmark paper |
|---|---:|---:|
| HMoRA w/o LW | 6.31% | 64.16% |
| HMoRA w LW | 3.90% | 63.88% |

Các số này là **reference**, không phải kết quả đã đạt. Notebook lưu accuracy nội bộ trong [0,1], chuyển ×100 khi so paper. `delta_pp` là điểm phần trăm: 63.50% so 63.88% → −0.38 pp.

Parameter count tái dựng: Base **97.421.336** trainables; Lightweight **60.344.912**. TP chia số trainables cho backbone gốc **1.543.714.304**, không chia tổng sau khi thêm adapter. Lightweight tính ra khoảng **3.9091%**; paper in 3.90%, nên không ép thay kiến trúc để làm tròn về đúng số in. Count giống gần đúng chỉ là kiểm tra kiến trúc, không chứng minh accuracy.

Bảng ghi `single_seed_complete` khi đã có kết quả seed 42 cho phương pháp đó, `NOT_RUN` khi chưa có. Đây là hoàn thành kế hoạch một seed, không có nghĩa tái lập đủ 5 seeds của paper. Paper không công bố đủ std và original subsets nên không có cơ sở tự tuyên bố “statistically identical”. Báo trực tiếp score seed42 và delta tham khảo, kèm các khác biệt protocol.

## 12. Paper và code public khác nhau: nên chọn gì?

Mặc định `adapter.semantics="paper"`, `scaling="none"` và LR/hyperparameters theo paper. Khác biệt đã đối chiếu:

| Vấn đề | Paper / cách chạy mặc định | Code public |
|---|---|---|
| Hybrid α | Cố định theo Eq. 8 | Logit α là parameter học được |
| CGJS certainty floor | Chặn entropy sau khi lấy trung bình | Chặn từng mẫu trước khi lấy trung bình |
| LoRA multiplier | Eq. 3 không có | alpha/sqrt(rank) |
| Source/output lengths | Budget riêng 1024/512 | Example tokenize pair chung 1024 |
| Accumulation backward | Trung bình loss theo accumulation | Example backward trước khi chia loss dùng log |
| Task position | Paper chưa nêu đủ; mặc định sinusoidal từ 0/right padding | Đuôi bảng sinusoidal 5000/left padding |
| Evaluation input/options | Truncate 1024, số options theo từng hàng (tái dựng) | Không truncate, số options cố định theo benchmark |
| README hyperparameters | LR2e-5, ε4, μ−2, λ.003, ηB2 với LW | LR5e-5, ε2, μ0, λ.005, ηB1.2 |

Không ghép âm thầm lệnh README với kết luận Table 2. Nếu muốn sensitivity run với module public, tạo ID mới, chọn `semantics="official"`, `scaling="rslora"`. **Runner notebook vẫn dùng lịch paper và budget source/target riêng**, không phải bản sao end-to-end `example_train.py`. Ghi đúng tên protocol trong báo cáo.

## 13. Lỗi thường gặp

**Bản sửa `2026-11-09-expert-memory-v2`:** log Colab thật của bản trước đã chạy đến step 2 với đỉnh gần 75 GiB trên A100 80GB rồi OOM trong `adapters.py`, ở sparse expert forward. Tối ưu CE riêng chưa đủ. Bản này thêm recomputation cho hàm sparse expert thuần toán học, để không giữ output lớn của từng expert qua toàn bộ các layer. Router/dropout nằm ngoài hàm và không chạy lại. Kiểm thử so output, input/parameter gradients và RNG với cách cũ trên CPU FP32/BF16 autocast, top-k/soft routing, independent/Hydra, và xác nhận giảm tensor lưu cho backward trong phép thử CPU. Không suy diễn các phép thử đó thành cam kết vừa A100 40/80GB hoặc số đo CUDA. Batch4×3, lengths, loss và siêu tham số không đổi. Build hiện ở cuối cell cài môi trường; nếu đã OOM, restart session trước khi dùng bản mới. Run đã có checkpoint từ code cũ cần giữ nguồn cũ để resume hoặc dùng experiment_id mới; không bỏ kiểm tra hash. Nếu chỉ có step0/2 và chưa checkpoint thì có thể dùng bản mới cùng ID, bắt đầu lại step0. Vì có recomputation, cần ghi rõ khi báo cáo throughput/VRAM so paper.

| Hiện tượng | Cách xử lý |
|---|---|
| `bf16 requires...` / GPU không hỗ trợ BF16 | Chọn runtime hỗ trợ; không tự đổi FP16 rồi gọi là cùng protocol |
| CUDA out of memory | Nếu lỗi tại `causal_lm_loss`/`cross_entropy`, dùng cell 5.2 mới: target-only chunked CE + recomputation, giữ batch4×3/smoothing0.1. Restart session để giải phóng model/traceback còn giữ VRAM, chạy lại notebook và kiểm tra step thực tế. Đây là tối ưu loss, không bảo đảm mọi batch vừa A100 40GB; chưa có số đo peak GPU sau sửa. Nếu lỗi eval, có thể giảm `eval_batch_size`. Nếu phải giảm training microbatch/tăng accumulation để vẫn batch12, tạo ID mới và báo token CGJS thay đổi |
| Không có model/dataset hoặc HTTP 401/403 | Kiểm tra repo/revision và quyền truy cập; thêm HF read token nếu dịch vụ yêu cầu |
| `Run config changed` | Khôi phục config ban đầu để resume, hoặc dùng experiment_id mới |
| `fingerprint differs` | Kiểm tra versions/revision; không bỏ assert để tiếp tục trên dữ liệu khác |
| Package ImportError sau pip | Restart session, chạy lại từ CONFIG. Không chỉ chạy lại import cuối |
| Colab Python mới hơn 3.12 | Chọn interpreter/runtime tương thích stack đã khóa; chưa xác minh stack này trên Python mới |
| Drive I/O error / hết chỗ | Kiểm tra quota, checkpoint staging và Trash; giữ checkpoint hoàn chỉnh và best trước khi dọn thủ công |
| W&B login hoặc project lỗi | Kiểm tra secret quyền truy cập notebook, entity, project và key; không in key khi debug |
| Đã train xong nhưng chưa có CSV | Chạy lại phần 15; nó tổng hợp từ `result.json` |

Không bật gradient checkpointing của backbone cho wrapper này: cache router cần được thiết kế lại để tương thích recomputation. Không dùng optimizer 8-bit, quantization, sequence packing hoặc đổi evaluation harness mà vẫn xem là cùng thí nghiệm.

## 14. Thư mục kết quả và cách lưu lại nghiên cứu

Mặc định kết quả nằm ở:

```text
MyDrive/HMoRA_reproduction/
  datasets/
    flan-.../flan.index.json
    flan-.../sample_indices.npy
    benchmarks-.../benchmark_manifest.json
    benchmarks-.../validation/*.jsonl
    benchmarks-.../test/*.jsonl
  qwen2_paper_v1/
    notebook_config.json
    parameter_counts.json
    per_seed_results.csv
    paper_comparison.csv
    learning_curves.png
    hmora_base/seed42/
      run_config.json
      environment.json
      environment.resume-....json
      history.jsonl
      tracking/
        metadata.json
        probe.json
        routing.jsonl
        task_decisions.jsonl
        gradient_conflict.jsonl
        experts.jsonl
        ranks.jsonl
        updates.jsonl
        probe_history.jsonl
        task_probe.jsonl
        task_variants.jsonl
        ablations.jsonl
      wandb_run_id.txt
      last.pointer.json
      best.pointer.json
      checkpoints/step-.../
        adapter.safetensors
        checkpoint.json
        tokenizer/
        training_state.pt
        COMPLETE.json
      validation/*.json
      test/*.jsonl
      test/metrics.json
      result.json
    hmora_light/seed42/...
```

Giữ notebook đã chạy, config, manifests và kết quả seed 42 của cả hai phương pháp; ghi GPU, dtype, versions, semantic profile, data sampling policy và mọi thay đổi protocol. Notebook có hàm `inspect_best_router` để mở đúng best checkpoint của wrapper. Checkpoint này không cùng layout với checkpoint tác giả; không load chéo trực tiếp bằng hàm của repo upstream.

Để tiến tới exact reproduction, cần xin tác giả: original FLAN/benchmark manifests, 5 seeds, final configs từng method, checkpoint/tokenizer revision và validation logs. Notebook không che các thông tin còn thiếu bằng default giả định.

## 15. Kiểm chứng đã làm khi bàn giao

- Đọc toàn bộ 22 trang paper được cung cấp; xem trực quan kiến trúc, bảng setup, lightweight và kết quả chính.
- Đối chiếu code public tại commit `71b45b63f58a7ca30d1ec834174eeca16587a694`.
- Kiểm tra notebook nbformat, cú pháp code cells và nguồn được nhúng.
- Kiểm thử CPU toán học, forward/backward, quota, benchmark splits/metrics, checkpoint và resume; test optional còn đối chiếu tiny model trực tiếp với các lớp upstream.
- Kiểm tra tracking bật/tắt cho ra cùng tensor trainable trên tiny CPU dù có dropout, gradient probes và can thiệp; kiểm tra run tracking bị ngắt/resume khôi phục cả weights và logs cơ chế giống run liên tục.
- Kiểm tra dispatcher thật trong notebook bằng mock: một lần gọi chạy đủ Base/LW seed42, không chạy lại run đã hoàn thành; kiểm tra báo cáo lấy trực tiếp seed42, bỏ qua file seed43 và không sinh mean/std qua seeds. Tổng bộ test local 63 tests; mã tự chứa trong notebook đạt 44 tests CPU.
- **Đã hoàn tất hai run Colab seed 42**: mean test 59,179% cho HMoRA và 60,056% cho lightweight. Checkpoint tốt nhất ở step 400/600; dừng sớm ở step 2400/2600. Xem [kết quả và nguồn artifacts](results/qwen2_paper_v1.seed42.json).

Kết quả hiện tại chưa đạt accuracy paper. Một seed không đủ để báo cáo độ biến thiên giữa các lần huấn luyện; các kiểm tra CPU không thay thế kiểm chứng số học và hiệu năng trên GPU.

## Nguồn

- [Paper ICLR 2025 trên OpenReview](https://openreview.net/forum?id=lTkHiXeuDl), và PDF trong project.
- [Repository tác giả, commit khóa](https://github.com/LiaoMengqi/HMoRA/tree/71b45b63f58a7ca30d1ec834174eeca16587a694).
- [FLAN public](https://huggingface.co/datasets/sordonia/flan-10k-flat).
- [Qwen2-1.5B base](https://huggingface.co/Qwen/Qwen2-1.5B).
- [Colab FAQ](https://research.google.com/colaboratory/faq.html).
- [W&B Python SDK](https://github.com/wandb/wandb/tree/v0.27.0), đặc biệt `wandb.init(id=..., resume="allow")` và [kiểm tra định dạng API key](https://github.com/wandb/wandb/blob/v0.27.0/wandb/sdk/lib/wbauth/validation.py).

Nếu chỉnh module trong project và muốn cập nhật notebook: chạy `python scripts/build_colab_notebook.py` ở môi trường có `nbformat`, sau đó `python scripts/validate_colab_notebook.py`. Không chỉ sửa file `.py` mà quên nguồn đã nhúng trong `.ipynb`.
