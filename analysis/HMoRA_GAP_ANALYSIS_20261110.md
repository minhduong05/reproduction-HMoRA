# Phân tích khoảng cách OpenBookQA của hai run HMoRA — 10/11/2026

**Kết luận:** artifacts và code load model xác nhận hai run dùng `Qwen/Qwen2-1.5B`, không phải Qwen2.5. Các siêu tham số chính khớp phần thí nghiệm trong paper. Chưa có bằng chứng xác định một nguyên nhân duy nhất cho khoảng thiếu OpenBookQA. Những điểm cần ưu tiên kiểm tra là khác biệt triển khai giữa notebook/paper/repo, protocol đánh giá chưa công bố đủ, và phân phối dữ liệu thực sự được tiêu thụ trước checkpoint best. Seed có thể ảnh hưởng nhưng chưa được đo, nên không thể dùng seed để giải thích mặc định khoảng cách 17–20 điểm phần trăm.

Phạm vi: đọc ba ZIP do người dùng cung cấp, hai result.json, run_config/environment/notebook_config, dự đoán từng câu, history, tracking/probe_history và mẫu metadata training. Đối chiếu paper PDF 22 trang và checkout tác giả tại commit `71b45b63f58a7ca30d1ec834174eeca16587a694`. Không chạy GPU, không train lại, không thay notebook hoặc trọng số của thực nghiệm.

**1. Kết quả đã xác nhận**

| | HMoRA gốc | Lightweight |
|---|---:|---:|
| Seed | 42 | 42 |
| Step kết thúc | 2.400 | 2.600 |
| Checkpoint best, được dùng test | 400 | 600 |
| Lượt mẫu đã tiêu thụ đến best | 4.800 | 7.200 |
| OpenBookQA đúng / tổng | 315/500 | 324/500 |
| OpenBookQA test | 63,00% | 64,80% |
| Paper Table 2 | 83,23% | 82,20% |
| Chênh lệch điểm phần trăm | −20,23 | −17,40 |
| Trung bình test 7 benchmark | 59,18% | 60,06% |
| Paper: trung bình test 7 benchmark | 64,16% | 63,88% |

Không dùng validation thay cho test. Trong từng run, toàn bộ kết quả test lấy từ cùng checkpoint best theo mean 7 validation benchmarks; không ghép best riêng từng benchmark.

**2. Có chọn nhầm Qwen2.5 không? Không thấy bằng chứng cho giả thuyết này.**

Cả hai run_config.json ghi model ID `Qwen/Qwen2-1.5B`, revision `8a16abf2848eda07cc5253dec660bf1ce007ad7a`. Code `build_model` gọi `AutoModelForCausalLM.from_pretrained` với đúng ID/revision này. Hash source trong environment.json của cả hai run khớp source hiện tại sau chuẩn hóa newline. Paper trang 7 nêu Qwen2 1.5B; README tác giả cũng dùng ID này.

Không dựa riêng vào trường `model_type=qwen2` để phân biệt Qwen2 với Qwen2.5, vì tên kiến trúc không nhất thiết xác định đúng thế hệ checkpoint. Bằng chứng chính ở đây là model ID, revision và code load đã ghi. Backbone weights không nằm trong các checkpoint adapter được xuất, nên audit này chưa tính SHA độc lập của file backbone thực tế trên Colab.

**3. Có đặt sai siêu tham số chính không? Các giá trị sau khớp mô tả paper.**

| Thông số | Paper | Run thực tế |
|---|---|---|
| Backbone | Qwen2 1.5B | Qwen/Qwen2-1.5B |
| Rank / experts / top-k | 8 / 8 / 2 | 8 / 8 / 2 |
| LR / warmup | 2e-5 / 500 | 2e-5 / 500 |
| Effective batch | 12 | 4 × 3 = 12 |
| Source / target tối đa | 1024 / 512 | 1024 / 512 |
| Dropout / label smoothing | 0,1 / 0,1 | 0,1 / 0,1 |
| Gamma balance / certainty | 1 / 0,4 | 1 / 0,4 |
| Auxiliary weight | 0,003 | 0,003 |
| Epsilon / mu | 4 / −2 | 4 / −2 |
| Hybrid bounds | 0,2 / 0,8 | 0,2 / 0,8 |
| LoRA+ eta_B cho lightweight | 2 | 2 |
| Max steps / eval interval / patience | 10.000 / 200 / 10 | 10.000 / 200 / 10 |

Nguồn paper: Sections 4–4.2, Appendix E.3, E.5, E.6. Một số thông số phụ như precision, clipping, weight decay exclusion, Adam betas/epsilon, vị trí của task encoder và revision chính xác không được paper đặc tả đầy đủ. Run dùng BF16 compute, backbone BF16, adapter FP32; clip norm 1; AdamW WD 0,01, betas 0,9/0,999, epsilon 1e-8. Chúng là lựa chọn triển khai, không phải toàn bộ đều đã được xác nhận trùng môi trường tác giả.

Không nên thay LR thành 5e-5 chỉ vì README public có giá trị đó: README không phải config Table 2.

**4. Khác biệt paper/repo/notebook là vấn đề có thật, chưa đo mức ảnh hưởng lên gap.**

Notebook là triển khai độc lập theo cách đọc paper (`semantics=paper`), không phải chạy nguyên training code public. Các khác biệt đã đối chiếu:

| Thành phần | Notebook đã chạy | Repo public tại commit đã khóa |
|---|---|---|
| LoRA output scaling | 1, theo phương trình không ghi multiplier | alpha/sqrt(rank), bằng 8/sqrt(8) ≈ 2,828 |
| Alpha ở hybrid layer | Cố định theo layer | Tham số học được |
| CGJS certainty floor | Clamp sau khi lấy mean entropy | Clamp entropy từng mẫu rồi lấy mean |
| Task encoder positions/padding | Sinusoidal bắt đầu từ 0, right padding | Đuôi bảng 5000 vị trí, left padding |
| LM/token accumulation | Chia loss cho accumulation trước backward | backward trước; chỉ chia giá trị dùng log |
| Ngân sách sequence train | Source 1024 và target 512 riêng | Example script truncate cặp source/target tổng 1024 |

Đây không chỉ là thay tên biến. Ví dụ scaling 1 và 2,828 làm biên độ adapter khác nhau; hai thứ tự clamp/mean không tương đương toán học. Với accumulation=3, gradient LM/token auxiliary của public example không được chuẩn hóa giống notebook, trong khi task auxiliary có luồng backward riêng. AdamW và clipping khiến không thể đơn giản suy ra mọi khác biệt này tương đương một LR cố định.

Những khác biệt là bằng chứng của giới hạn tái dựng, **không phải bằng chứng rằng đổi sang tất cả hành vi repo sẽ đạt paper**. Public README còn dùng epsilon=2, mu=0, gamma=0,98/0,5, lambda=0,005, eta_B=1,2 và LR=5e-5; chúng khác phần paper đang đối chiếu. `train.py` public còn dùng mixture ARC-E/ARC-C/BoolQ/OpenBookQA/PIQA, không phải protocol FLAN của paper. Không có bằng chứng Table 2 được tạo bằng script đó; cũng không được suy ra tác giả dùng test để train.

Các test CPU/parity hiện có kiểm tra nhiều phép tính, nhưng không chứng minh end-to-end CUDA/BF16 training parity của profile paper hay tái lập accuracy. Hai tối ưu memory mới giữ lại hàm toán pure expert/CE và được test CPU; chưa có thí nghiệm CUDA đối chứng bật/tắt toàn bộ tối ưu để lượng hóa ảnh hưởng số học của chúng lên training trajectory.

**5. Nguồn FLAN đúng link, nhưng đúng nguồn chưa có nghĩa đúng sampled population.**

Paper E.1, trang 16, footnote 1 trỏ tới `sordonia/flan-10k-flat`. Notebook dùng chính dataset đó, revision `b705fa3a8752f0e887746a2583e827ee01fb06d4`, chứa 10.912.677 hàng theo log chuẩn bị dữ liệu. Đây là bản phân phối/subset FLAN được dẫn, không phải toàn bộ FLAN v2 gốc từ tất cả 473 datasets.

Notebook điều chỉnh bốn mixture về T0-SF 52,5%, Muffin 31,5%, SNI 10,4%, CoT 5,6%, bằng sampling **có hoàn lại** trong từng pool rồi shuffle. `split_train_only=False` có nghĩa đọc outer split `train` của HF dataset nhưng không lọc riêng cột metadata `split`; không thể gọi nó là chỉ gồm original train examples của mọi task.

Paper không cho biết sampled indices, dataset seed, cách thay đổi tỷ lệ, sampling có hoàn lại hay không, cân bằng từng task/template và chính sách với cột split. Do đó hiện không thể chứng minh tập 10M của notebook trùng tập 10M tác giả.

10M của notebook là 10M lượt chỉ mục, không bảo đảm 10M hàng khác nhau. Chẳng hạn log pool counts người dùng đã gửi có Muffin 560.438 hàng nhưng quota 3.150.000 lượt. Lấy lặp là bắt buộc nếu giữ quota đó trong pool này. Với toàn bộ pool counts từ log và sampler đang dùng, kỳ vọng lý thuyết số chỉ mục nguồn khác nhau trong 10M là khoảng 3,324 triệu; đây là phép tính kỳ vọng, **không phải số unique đã đếm từ sample_indices.npy** và không phải lý do đã chứng minh của accuracy gap. Các best checkpoint chỉ tiêu thụ 4.800/7.200 lượt nên không thể dùng mức lặp của toàn bộ 10M để kết luận mức lặp thực tế của chúng.

Đúng tỷ lệ bốn mixture chưa đảm bảo cùng tỷ lệ OpenBookQA, các task khoa học hoặc từng template bên trong mỗi mixture. Đây là giả thuyết quan trọng cần đo exposure, không nên tùy ý tăng OpenBookQA train chỉ để khớp bảng.

**6. Phải tách ba loại seed.**

- Dataset seed 42: dựng và shuffle danh sách 10M chỉ mục.
- Training seed 42: khởi tạo adapter/router/task encoder, dropout và thứ tự đi qua danh sách dữ liệu. `CursorBatches` còn tạo randperm riêng từ training seed.
- Benchmark seed 42: tạo subsets/ordering benchmark. OpenBookQA của hai run dùng đủ cùng 500 test questions, nên seed này không giải thích gap bằng việc bốc phải một test subset khó hơn; tuy nhiên nó có thể ảnh hưởng checkpoint selection qua các benchmark khác.

Đổi training seed hoặc dataset seed có thể đổi những task/template đi vào 4.800/7.200 lượt trước checkpoint best. Một seed không cho biết phương sai huấn luyện. Nhưng chưa có cơ sở hứa chạy 5 seeds sẽ bù được 17–20 điểm OpenBookQA. Không được dùng sai số binomial của một tập test để thay thế phương sai giữa training seeds.

Trong mẫu metadata đã ghi đến best, có 156 cặp (step, original_index) khác nhau ở base và 204 ở light; mỗi bên thấy một sự kiện task name chứa openbookqa. Đây chỉ là các bước được tracking lấy mẫu, **không phải toàn bộ 4.800/7.200 lượt**; không được suy ra mỗi model chỉ thấy một mẫu OpenBookQA. Muốn đếm đầy đủ cần sample_indices.npy và metadata nguồn tương ứng. Các ZIP hiện tại chỉ chứa qwen2_paper_v1, chưa chứa thư mục datasets/ với FLAN manifest/index.

**7. Log cho thấy tối ưu train đang hoạt động, nhưng validation đạt đỉnh sớm.**

Train probe cố định 32 mẫu, không phải benchmark: NLL của base giảm khoảng 2,941 → 2,284; lightweight 2,941 → 2,278. Trong khi đó, mean validation tốt nhất ở step 400/600 rồi không cải thiện đủ để vượt best trong 10 lần kiểm tra tiếp theo. Điều này cho thấy objective train và chất lượng benchmark không tiến triển đồng thời. Nó phù hợp với nhiều khả năng: khác biệt phân phối train/eval, quá trình thích nghi làm mất khả năng ban đầu, tác động auxiliary/optimizer hoặc nhiễu selection. Chưa đủ để khẳng định một cơ chế cụ thể.

OpenBookQA validation cao nhất quan sát trong history của base chỉ khoảng 65,2%, vẫn xa 83,23% paper. Vì vậy không nên mặc định chỉ cần train tiếp đến 10k hoặc chọn checkpoint theo riêng OpenBookQA là giải quyết được gap.

**8. Những lỗi đánh giá cơ bản đã kiểm tra được.**

Theo `OPENBOOKQA_AUDIT_20261110.json`:

- Dùng đủ 500 original test indices 0–499; hai model có cùng source và answer.
- So từng câu với config main, test split của HF OpenBookQA tại revision đã khóa: không khác câu hỏi, lựa chọn, đáp án hoặc formatter.
- A/B/C/D có một token, IDs 32/33/34/35, theo tokenizer xuất từ checkpoint best.
- Đầu vào đã bọc chat prompt dài nhất 136 tokens: không có truncation tại 1024.
- Prediction khớp argmax của scores lưu; accuracy khớp counts/result.json.
- Hoán vị nhãn đồng nhất đạt cao nhất trong 24 hoán vị toàn cục.
- Hai model cùng sai 159 câu; base đúng riêng 17, light đúng riêng 26. Đây là cơ sở chọn ví dụ kiểm tra, không chứng minh training seed hay routing là nguyên nhân.

Các kiểm tra trên chưa tái tính logits từ model, chưa loại trừ mọi khác biệt trong forward hoặc prompt protocol tác giả. Repo evaluator dùng role `human`, còn train dùng `user`; notebook đang giữ khác biệt đó. Chưa biết evaluator thật tạo Table 2 có giống chính xác evaluator public không. Cấu hình `additional` có thêm facts không được notebook dùng; formatter OpenBookQA public cũng không đưa fact1 vào prompt. Vì vậy chưa có bằng chứng rằng thiếu facts là lỗi, và không nên tự thêm facts rồi coi số mới là cùng protocol.

**9. Một điểm số học của bảng paper cần làm rõ, không phải cáo buộc.**

Nếu có đúng 5 runs, mỗi run đánh giá cùng quy mô 500 câu bằng accuracy không trọng số, thì:

`mean_accuracy_percent = 100 * sum(correct_i) / (5 * 500) = 0,04 * integer`.

Do đó các số làm tròn hai chữ số phải nằm trên lưới 0,04 điểm %. HMoRA gốc 83,23% không thỏa điều này: hai giá trị gần nhất là 83,20 và 83,24. 82,20% của lightweight thì có thể. Một số baseline cũng có điểm tương tự cần làm rõ.

Điều này có thể phản ánh khác biệt chưa báo cáo ở số lần chạy, mẫu được chấm, cách averaging, phiên bản bảng hoặc lỗi nhập số. Nó **không chứng minh số liệu giả, paper sai, hoặc giải thích được khoảng cách 20 điểm**. Nhưng nó cho thấy chưa thể giả định đã biết đầy đủ protocol chỉ từ đoạn mô tả. Cần hỏi tác giả raw correct/total từng seed và evaluation script/config thực sự của Table 2.

**10. Thứ tự kiểm chứng tiếp theo, tiết kiệm GPU.**

1. Giữ nguyên kết quả và checkpoints hiện có. Hoàn tất exposure audit bằng FLAN manifest/index; đếm task/template, source split và overlap với validation/test. Đây là kiểm tra CPU, không train lại.
2. Chạy evaluation-only trên validation OpenBookQA của pretrained Qwen2-1.5B và các checkpoint best hiện có. Dùng cùng model revision, tokenizer và scorer; xác định trước fine-tuning model đã ở mức nào và fine-tuning đã tăng/giảm bao nhiêu. Chưa cần chạy 5 seeds.
3. Dùng validation để kiểm tra invariance theo batch size/padding và đối chiếu current scorer với scorer public. Nếu khảo sát prompt khác, báo là phân tích sensitivity; không chọn protocol bằng cách tối ưu test đã xem.
4. Với controlled implementation comparison, phải train từ đầu run mới khi thay scaling, learned alpha, CGJS, task encoder hoặc accumulation. Không bật `semantics=official` trên checkpoint đã train `paper` rồi xem đó là kiểm chứng hợp lệ.
5. Khi pipeline và semantics ổn định mới kiểm tra thêm training/data seed, giữ các yếu tố còn lại cố định. Chỉ thay một yếu tố hoặc thiết kế factorial rõ ràng.
6. Xin tác giả: exact model revision; final Table 2 training/eval configs; sampled FLAN indices và sampler; preprocessing/filter/split policy; checkpoint best và steps; raw per-seed OpenBookQA correct/total; zero-shot/few-shot/facts protocol. Không gửi tin cho tác giả tự động trong lượt audit này.

**Đoạn có thể dùng trong báo cáo:**

> Chúng tôi tái dựng HMoRA trên Qwen2-1.5B với các siêu tham số chính theo paper và nguồn FLAN được tác giả dẫn. Với seed 42, OpenBookQA test đạt 63,0% cho HMoRA gốc và 64,8% cho lightweight, thấp hơn lần lượt 20,23 và 17,40 điểm phần trăm so với Table 2. Audit đã xác nhận cùng 500 câu test, nhãn đúng theo bản dữ liệu khóa revision, không truncation và nhất quán giữa scores, predictions và accuracy. Tuy nhiên, sampler 10M chưa được xác nhận trùng tác giả, còn những khác biệt giữa công thức paper và code public ở scaling, hybrid alpha, CGJS, task encoder và gradient accumulation. Vì chưa có đối chứng end-to-end hoặc raw per-seed results của tác giả, chúng tôi chưa quy nguyên nhân cho seed hay một thành phần cụ thể. Kết quả hiện tại là tái dựng có truy vết, chưa đạt mức tái lập accuracy được công bố.

**Nguồn và bằng chứng**

- Paper người dùng cung cấp: `3690_HMoRA_Making_LLMs_More_Ef.pdf`, đặc biệt trang 6–8, 16–19; [bản công bố ICLR](https://proceedings.iclr.cc/paper_files/paper/2025/file/e43a33994a28f746dcfd53eb51ed3c2d-Paper-Conference.pdf).
- [Repo tác giả](https://github.com/LiaoMengqi/HMoRA); checkout đối chiếu `71b45b63f58a7ca30d1ec834174eeca16587a694`, các file `hmora/model.py`, `example_train.py`, `train.py`, `utils/setup.py`, `utils/evaluator.py`.
- [Model Qwen/Qwen2-1.5B](https://huggingface.co/Qwen/Qwen2-1.5B).
- [Nguồn FLAN paper dẫn](https://huggingface.co/datasets/sordonia/flan-10k-flat).
- Run artifacts: ba ZIP `qwen2_paper_v1-20261110T034755Z-1-001/002/003.zip`; metadata đã đọc tại `tmp/openbookqa_zip_audit/qwen2_paper_v1/`.
- Audit dữ liệu/dự đoán đã lưu: `analysis/OPENBOOKQA_AUDIT_20261110.json` và `.md`.

Tôi không sửa notebook/hyperparameters hoặc chạy thêm fine-tuning để viết báo cáo này. Những nhận định nhân quả chưa được kiểm chứng đều được giữ ở mức giả thuyết.
