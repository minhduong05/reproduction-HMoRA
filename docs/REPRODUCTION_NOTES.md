# Những điểm phải biết khi đối chiếu kết quả

## Điều gì đã được làm

Project triển khai độc lập các thành phần model, data pipeline, trainer, evaluator, checkpoint/resume và routing analysis. Không có kết quả huấn luyện 1.5B đã được tạo. Các config là điểm xuất phát thực nghiệm, không phải bằng chứng đạt accuracy paper.

## Profile official bổ sung

Đã đối chiếu trực tiếp source tại commit `71b45b63f58a7ca30d1ec834174eeca16587a694` và thêm cấu hình README/run_train.sh. Xem [OFFICIAL_ALIGNMENT.md](OFFICIAL_ALIGNMENT.md) để chạy và xem phạm vi parity. Bảng bên dưới mô tả **protocol paper cũ**, trừ các dòng có nhắc rõ official; không dùng bảng này làm đặc tả cho hai lệnh public mới.

## Các khác biệt có chủ đích và thông tin chưa công bố

| Vấn đề | Paper / public code | Chính sách project |
|---|---|---|
| Alpha theo layer | Eq. 8 mô tả hàm cố định; code tạo parameter ở layer hybrid | `semantics=paper` cố định; `official` học logit |
| Clipping certainty | Eq. 11: max(mean entropy, floor); code: mean(max entropy từng mẫu, floor) | Có hai chế độ riêng, không đồng nhất hóa |
| LoRA multiplier | Eq. 3 không có; code dùng alpha/sqrt(r) cả khi cờ rs-scaling tắt | `scaling` chọn none/lora/rslora; default paper là none |
| Top-k | Eq. 15 giữ top-k **probability** rồi softmax lần nữa | Giữ double-softmax; không thay bằng softmax logits top-k hoặc renormalize |
| Hybrid sparse gate | Eq. 7 có thể khiến cách đọc thứ tự top-k không rõ; code trộn trước rồi sparsify | Theo thứ tự public code cho cả hai chế độ |
| Chỉ số layer | Paper dùng l/L; code lấy max layer index làm mẫu số | Default `last_index` (0…27 chia 27); hỗ trợ `layer_count` |
| Task encoder positions | Paper không chỉ rõ positional encoding; code dùng sinusoidal lấy cuối bảng 5000 | Paper dùng sinusoidal bắt đầu từ 0/right padding; official lấy đuôi bảng 5000/left padding, task embedding nối sau |
| Tokenizer/length | Paper: source 1024, target 512; example code truncate tổng 1024 | Paper tách budget source 1024/target 512; official tokenize pair chung budget 1024 |
| Task auxiliary batch | Public code gom source của nhiều microbatch | Tính task auxiliary trên effective batch; token auxiliary theo microbatch |
| Gradient accumulation | Public example backward trước khi chia loss để log | Paper chia loss trước backward; official giữ backward không chia như source public |
| Evaluation formatter | Public code dùng role human; train dùng user | Hai formatter được giữ explicit trong config; không âm thầm sửa |
| Padding evaluation | Public evaluator lấy vị trí cuối tensor | Project lấy vị trí cuối không-padding; tokenizer right padding |
| Expert execution | Public code dùng dense matrix projections cho tất cả experts | Paper dispatch thưa; official dùng dense projections và gate rank channels như source public |
| Optimizer details | LR/warmup/AdamW được nêu; nhiều giá trị phụ không nêu đủ | Paper: WD .01, clip 1; official: WD mọi tham số trainable, không clip, scheduler constant_with_warmup |
| 5 seeds | Paper yêu cầu lặp 5 lần; không thấy công bố danh sách | Default 42–46, fixed subset seed 42 |
| FLAN 10M indices | Tỷ lệ 4 mixture có, chỉ số 10M mẫu không có | Lấy mẫu có hoàn lại trong mixture; ghi SHA, revision, quotas |
| Benchmark indices | Table 7 cho số lượng, không cho chỉ số mẫu gốc | Seeded disjoint splits và manifest; không khẳng định trùng tác giả |
| Baseline tuning | Paper nói có tìm hyperparameter và báo cáo tốt nhất | Config mô phỏng kiến trúc E.2; search space, best hyperparameters chưa có |
| E.7 LLaMA | Paper đổi gamma_c=.8, eta_B=4, steps=20k, eval=1k | Template có sẵn, prompt/model access và thực nghiệm chưa xác minh |
| E.8 router selection | Nêu task router, Figure 4 nêu layer cuối; module chưa rõ đầy đủ | Chọn task router cuối theo module order, ghi router key; cho chọn thủ công |
| Appendix E.5 nội dung và bảng | Có lỗi đánh máy: hàng alpha khoảng .2 ghi mu=-.135; câu kết nêu epsilon=0,mu=-2 là tốt nhất dù bảng tốt nhất epsilon=4,mu=-2 | Config chính theo Section 4.2; sweep constant alpha .2 dùng mu=-1.35 thay vì sao chép lỗi bảng |

Do các điểm trên, **chỉ từ paper và repository public hiện có chưa thể bảo đảm tái lập chính xác từng số báo cáo**. Muốn đạt mức đó cần xin tác giả manifests/sampled indices, prompt và tokenizer revisions, các config thực nghiệm cuối cùng, seed list, cùng checkpoint hoặc logs để kiểm tra chéo.

## Mức kiểm chứng hiện tại

- Kiểm thử toán học CGJS và cách clipping, sparse routing, auxiliary balance và gradient flow.
- Xác nhận task encoder không dùng target; labels bỏ prompt/padding.
- Xác nhận shared router tái sử dụng gate trong một forward và không đếm loss nhiều lần.
- Train/eval/checkpoint/resume offline trên Qwen2 ngẫu nhiên cỡ nhỏ.
- So trọng số resume và uninterrupted bằng equality chính xác trên CPU.
- Đã tải/chuẩn hóa thành công 7 benchmark public theo revisions đã pin, xác nhận số lượng mẫu ở Table 7 và các chỉ số split; manifest tại `manifests/benchmarks.seed42.json`.
- Đã tạo thành công MMLU task probe 5700 mẫu từ 57 subjects, mỗi subject 100 mẫu; manifest tại `manifests/mmlu_probe.seed42.json`.
- Đã hoàn tất hai run Qwen2-1.5B trên Colab, profile paper, seed 42: mean test 59,179% (HMoRA) và 60,056% (lightweight). [Kết quả và nguồn artifacts](../results/qwen2_paper_v1.seed42.json) ghi lại scores, checkpoint selection và SHA256. Chưa xác nhận accuracy paper, độ biến thiên nhiều seed, accuracy pretrained hoặc parity end-to-end CUDA/BF16; chưa có đối chứng hiệu năng trên A40.
- Không hỗ trợ gradient checkpointing vì cache router phải tương thích recomputation; wrapper chặn checkpointing đã bật khi khởi tạo. Không bật thủ công sau đó.
- Checkpoint `last/training_state.pt` chỉ dùng file do chính project tạo. Không có distributed training hoặc optimizer sharding.

## Tiêu chí hoàn tất tái lập

1. Có model/dataset revisions và toàn bộ split/sampling manifests.
2. Thống nhất một semantic profile; mọi baseline có cùng tokenizer/prompt/eval protocol.
3. Log parameter counts, LR groups, routing entropy, effective batch và train/validation history.
4. Không dùng test để tune, chọn checkpoint theo mean 7 validation metrics.
5. Đủ 5 training seeds và mean/std cho Table 2; ablation dùng protocol đã khóa.
6. Báo cáo mọi thay đổi so paper và khoảng cách kết quả, không đổi protocol sau khi nhìn test để "khớp số".
7. Nếu làm E.8, dùng đủ 100 câu/subject từ 57 subjects, có phân tích collapse.

## Hướng mở rộng nghiên cứu sau reproduction

Các điểm triển khai trên có thể chuyển thành câu hỏi kiểm chứng: ảnh hưởng batch thật lên token CGJS; tác dụng riêng của entropy floor theo mẫu và theo batch; alpha fixed so với learned; task encoder có thật sự phân biệt task sau khi kiểm soát prompt templates và contamination. Đây là giả thuyết để thực nghiệm, **chưa phải tuyên bố tính mới**.
