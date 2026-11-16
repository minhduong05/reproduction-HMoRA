# Kết quả notebook02 và phạm vi tái lập

Run `qwen2_author_base_seed42_v3` hoàn tất16/11/2026. [Kết quả machine-readable](../results/qwen2_author_base_seed42_v3.seed42.json) lấy trực tiếp từ result.json trong artifacts, có SHA256 của member nguồn. Chỉ công bố summary, code và hướng dẫn; không kèm ZIP, weights, cache hoặc training text.

Các phép đo bổ sung trong training được công bố tại [diagnostics JSON](../results/qwen2_author_base_seed42_v3.diagnostics.json), [định nghĩa/coverage và bảng số đo](AUTHOR_TRAINING_DIAGNOSTICS.md). Xem [suy luận OpenBookQA, commit/PR và lời giải thích upstream](OPENBOOKQA_EVIDENCE_AND_REASONING.md) để phân biệt evidence, interpretation và những phép kiểm tra chưa thực hiện.

## Kết quả

Best step3000, dừng5000, seed42, Qwen2-1.5B, A10080GB, FP32. Mean test **60,904659%**, paper64,16%; tăng1,725680điểm so HMoRA gốc notebook01. OpenBookQA334/500=66,8%, paper83,23%. Chưa tái lập accuracy paper.

Checkpoint được chọn bằng mean7validation, không chọn best riêng OpenBookQA và không dùng test để chọn checkpoint. Source hashes của20support files khớp environment run. Đây là kiểm tra provenance, không phải tái tính forward/logits hay hash độc lập của backbone trên Colab.

## Audit dữ liệu thực tế

Tại best,36.000lượt mẫu gồm T0-SF18.762, Muffin11.414, SNI3.779, CoT2.045, gần quotas52,5/31,5/10,4/5,6. Có35.760unique original indices; không có bằng chứng prefix training bị chi phối bởi lặp vài mẫu.

241lượt OpenBookQA-related gồm173lượt trả lời câu hỏi thường có supporting fact,19lượt question→fact,44lượt sinh fact,4lượt SNI chọn đáp án và1lượt task chủ ý sinh đáp án sai.236unique source–target pairs được lấy lại từ đúng pinned FLAN revision và kiểm tra hash khớp exposure log. Cả241lượt không bị truncate bởi pair budget1024. Những dạng task này khác format evaluation question+options/no-fact/letter scoring; chưa có ablation xác định tác động nhân quả lên gap.

OpenBookQA test có đủ500unique source indices; source/options/labels khớp official main pinned revision. A/B/C/D là single-token32/33/34/35; input bọc dài nhất136tokens. Predictions khớp argmax, metrics đúng, không NaN/Inf; identity là global label mapping tốt nhất duy nhất trong24hoán vị. Kiểm tra predictions cả7benchmark đều khớp metrics. Chưa chạy lại model để xác minh logits.

### Question exposure và original splits

- Original split tại best:28.844train,3.517validation,3.639test. Outer split train của HF không đồng nghĩa mọi original task split đều là train.
- 17/500question stems test xuất hiện trong source hoặc target của236OpenBookQA-related pairs;16còn trong retained source sau tokenizer. Tìm kiếm dùng normalized lowercase/alphanumeric substring và có thể khớp few-shot demonstrations.
- Không thấy question và đủ4choice texts cùng xuất hiện trong một retained source. Không gọi đây là17fullMCQ/gold-label pairs đã học thuộc.
- Đây không phải decontamination toàn corpus hay toàn36kcontent. Các số không overlap hậu kiểm không thay thế official500test score, và không chứng minh clean test.

Vì vậy kết quả phải đi kèm giới hạn question-level exposure. Không suy ra paper có cùng overlap; overlap cũng không giải thích điểm thấp hơn vì có thể làm đánh giá thuận lợi hơn.

### Native fixed-option scorer

Actual option counts khác native fixed vocabulary ở11ARC-E,7ARC-C và360MMLU-Pro rows. Không có final prediction chọn nonexistent option; masking các score thừa không sửa thêm câu nào. Một ARC-E gold ởoption thứ5 không được native4-option scorer chấm; thiếu logit thứ5 nên không tái tính chính xác được từ file. OpenBookQA không có option-count mismatch.

## Những thông tin upstream chưa phục hồi được

Tác giả cho biết processed data không còn được giữ lại ([Issue1](https://github.com/LiaoMengqi/HMoRA/issues/1#issuecomment-3002966255)). Trong [Issue3](https://github.com/LiaoMengqi/HMoRA/issues/3#issuecomment-3016312567), tác giả xác nhận batch hiệu dụng12, step sau accumulation, không train hết epoch và final dataset hơn200.000mẫu. Chưa đủ thông tin nối mô tả đó với10Msubset trong paper. Không suy ra đổi notebook thành200krows sẽ sửa gap.

Nhánh mixed-precision/direct benchmark mixture trong train.py được bổ sung bởi người đóng góp ở [PR5](https://github.com/LiaoMengqi/HMoRA/pull/5); không coi đây là bằng chứng về original Table2 FLAN pipeline. [Issue2](https://github.com/LiaoMengqi/HMoRA/issues/2#issuecomment-3012277891) xác nhận last-token answer-logit evaluation và SWAG/CommonsenseQA lấy test từ validation có label.

Các kết quả hiện tại hỗ trợ tiếp tục điều tra final task/template distribution và protocol train–eval; chưa xác định một root cause duy nhất cho gap. Một seed không đủ đo phương sai training. Không có kết luận về tính hợp lệ của kết quả tác giả từ audit này.

## Code và kiểm thử

[Notebook02](../02_HMoRA_Author_Code_Base_Colab.ipynb) tự chứa support code, khóa upstream commit; dùng native HMoRA/evaluator và example helpers, cộng paper selection/checkpoint/resume/telemetry. [Hướng dẫn](../HUONG_DAN_02_HMoRA_AUTHOR_COLAB.md).

Kiểm tra tiny CPU:73tests toàn project và10tests chạy từ support code xuất độc lập của notebook, gồm đối chiếu từng update với train() upstream, tracking/RNG, interrupted resume và PNG/PDF rendering. Để chạy môi trường kiểm thử local có các dependency cần thiết:

```bash
python -m pip install -e ".[dev,research,upstream]"
python -m pytest -q
```

Native parity tests cần checkout repo tác giả tại commit notebook đã khóa; đặt `HMORA_UPSTREAM` trỏ tới checkout đó. Kiểm thử không phải bằng chứng model1.5B/CUDA bit-equivalent hoặc đạt accuracy paper. Thí nghiệm lần1 và lần2 không phải single-factor ablation.
