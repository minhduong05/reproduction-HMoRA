# OpenBookQA: bằng chứng, lịch sử upstream và suy luận

Ngày tổng hợp16/11/2026. Đối tượng là run `qwen2_author_base_seed42_v3`, Qwen2-1.5B, seed42, FP32, best3000/last5000. Mục tiêu tài liệu là giải thích **điều đã biết và điều chưa biết** về gap OpenBookQA, không chọn lại protocol dựa trên test hoặc khẳng định một nguyên nhân chưa được kiểm chứng.

Nguồn nội bộ công khai: [test results](../results/qwen2_author_base_seed42_v3.seed42.json), [diagnostics JSON](../results/qwen2_author_base_seed42_v3.diagnostics.json), [định nghĩa số đo](AUTHOR_TRAINING_DIAGNOSTICS.md), [audit dữ liệu](AUTHOR_RUN_RESULTS.md). Các aggregate đọc từ artifacts; không có GPU counterfactual inference mới trong phân tích này.

## 1. Các mốc upstream và ý nghĩa của chúng

| Mốc | Bằng chứng công khai | Điều có thể kết luận |
|---|---|---|
|25/06/2025: trả lời yêu cầu datasets | [Issue1, tác giả](https://github.com/LiaoMengqi/HMoRA/issues/1#issuecomment-3002966255) | Processed data/thí nghiệm trên server không còn được giữ lại; tỷ lệ training data có thể ảnh hưởng đáng kể kết quả |
|27/06/2025: làm rõ evaluator | [Issue2, tác giả](https://github.com/LiaoMengqi/HMoRA/issues/2#issuecomment-3012277891) | Chọn answer token có logit lớn nhất; SWAG/CommonsenseQA test lấy từ validation có label |
|29/06/2025: làm rõ lượng train | [Issue3, tác giả](https://github.com/LiaoMengqi/HMoRA/issues/3#issuecomment-3016312567) | Step tính sau gradient accumulation, batch hiệu dụng12, không train hết epoch; final training dataset hơn200.000mẫu |
|14/07/2025: mixed precision | [Issue4, tác giả](https://github.com/LiaoMengqi/HMoRA/issues/4#issuecomment-3069718492) | Khi trả lời, code chưa hỗ trợ mixed precision rõ ràng và tác giả chưa có thí nghiệm riêng đo ảnh hưởng của nó |
|15/07/2025: contributor commit | [`e00fb242…`](https://github.com/LiaoMengqi/HMoRA/commit/e00fb242d305dfda43acb83475eab59ead11dda6) | Bổ sung mixed precision và direct multi-task ARC/BoolQ/PIQA/OpenBookQA |
|15/07/2025: merge PR5 | [`18538ecc…`](https://github.com/LiaoMengqi/HMoRA/commit/18538eccd01f41867b2fc80800fb2612d9e8e359), [PR5](https://github.com/LiaoMengqi/HMoRA/pull/5) | Nhánh do EmberNoWeither đóng góp được merge vào main; thêm train.py/run_train.sh/multitask_datasets.py và mở rộng evaluation |
|09/10/2025: commit notebook khóa | [`71b45b63…`](https://github.com/LiaoMengqi/HMoRA/commit/71b45b63f58a7ca30d1ec834174eeca16587a694) | Commit message Update README.md; đây là snapshot public dùng cho notebook02 |

Ngày ở bảng là ngày comment hoặc git commit metadata, không phải ngày tác giả chạy thí nghiệm paper. Không đồng nhất việc một code path xuất hiện trên main sau PR với bằng chứng nó đã tạo Table2.

### Vì sao lịch sử này quan trọng?

`train.py` hiện tại dùng direct mixture ARC-E/ARC-C/BoolQ/OpenBookQA/PIQA; đó là phần bổ sung qua PR5, còn paper E.1 mô tả FLAN. Direct OpenBookQA loader dùng question+options→letter, rất gần evaluation format. Tuy nhiên **không có căn cứ lấy nhánh đó thay FLAN rồi gọi kết quả mới là tái lập original Table2**. Việc tăng trực tiếp exposure OpenBookQA có thể đổi kết quả nhưng là một thí nghiệm khác.

Tương tự, public code có BF16 không chứng minh paper dùng đúng BF16 branch đó. Notebook02 dùng FP32 theo example_train.py; khác với run01 BF16 backbone/compute và FP32 trainables. Native code/scaling/loss được dùng trực tiếp, nhưng precision/kernel/hardware/dataset cuối vẫn không khép kín original experiment.

## 2. Nguồn FLAN đúng chưa đủ để khôi phục tập cuối

Paper AppendixE.1 dẫn [sordonia/flan-10k-flat](https://huggingface.co/datasets/sordonia/flan-10k-flat), mô tả10Msubset và quotas52,5/31,5/10,4/5,6. Notebook tải đúng pinned source, dựng10Mindex có hoàn lại. Nhưng comment Issue3 nói final training dataset hơn200k, và không có processed indices/selection script gốc để nối hai mô tả này.

**Suy luận được hỗ trợ:** final dataset/task-template sampling chưa được khôi phục đầy đủ. **Chưa thể suy ra:** tác giả chắc chắn dùng đúng200k, notebook chỉ cần đổi rows là khớp, hoặc chênh quy mô dataset là nguyên nhân đủ cho16,43điểm gap.

At best notebook thấy36.000lượt,35.760unique original indices, actual quotas gần paper. Train không hết10M tự nó không sai vì paper dùng early stopping/cap và tác giả xác nhận không train hết epoch. Tỷ lệ original-index duplicates chỉ240/36.000không hỗ trợ giả thuyết model chủ yếu học đi học lại vài câu. Chưa có source hashes/indices gốc của paper để đối chiếu distribution ở từng task/template.

## 3. Bằng chứng tập trung vào OpenBookQA

### 3.1 Test và score đã kiểm tra được

- Đủ500câu OpenBookQA main test pinned revision, source/options/gold labels khớp official data; luôn4options.
-334/500=66,8%, thấp hơn mean paper83,23% **16,43điểm**. Source support hashes khớp run environment; không thấy modelID Qwen2.5.
- Predicted index khớp argmax scores, không NaN/Inf; identity tốt nhất trong24global label permutations.
- Input test bọc dài nhất136tokens;241training draws OpenBookQA-related không bị truncate;236uniquepairs được lấy lại từ cùng FLAN revision và so hash đúng.
- Step3000được chọn đúng mean7validation; OBQAvalidation67,8%. OBQAvalidation cao nhất69,4%ở4200, chưa đủ bằng chứng chỉ đổi criterion chọn checkpoint là giải quyết gap.

Các kiểm tra này loại trừ nhiều lỗi file/data/tokenization đơn giản, **không xác minh lại forward/logits bằng nạp model**. Calibration/scorer không được chỉnh để tăng test score trong report.

### 3.2 Task/template exposure khác benchmark format

241OpenBookQA-related draws chỉ chiếm0,6694%prefix36k.173lượt trả lời câu hỏi thường có supporting fact;19question→fact;44free-fact generation;4SNIanswer selection;1task chủ ý sinh incorrect answer. Target format gồm answer text, `(D).`, `(4).`, `II.`… chứ không chỉ uppercase A/B/C/D.

Test native là question+4options/no-fact/letter-logit scoring. **Khác biệt format/information đã được đo**, nhưng chưa đo causal effect bằng validation inference/ablation. Không được đếm241task events thành241fullMCQ cùng format; cũng không được nói chỉ4lượt học classification vì parenthesized/index targets và các task khác vẫn dạy chọn đáp án.

Dùng thêmfact tại evaluation có thể giúp nhưng đổi thông tin bài; scoređó phải ghi diagnostic protocol riêng. Public format_openbookqa không đưa fact1vào prompt, nên thiếufact chưa thể gọi là lỗi notebook so với native public code.

### 3.3 Original splits và question exposure

7.156/36.000draws ở best có original validation/test metadata; outerHFtrain không bảo đảm original-train-only. Trong các OpenBookQA-related pairs, normalized question-stem search tìm17/500test questions trong source/target,16còn trong retained input. Không tìm thấy question+cả4choice texts trong một retained source.

Đây là question-level exposure, có thể khớp demonstrations, **không phải17fullMCQ+gold labels đã học thuộc**. Audit chỉ236pairs liên quan OpenBookQA, không phải full36kcontent hoặc pretraining corpus. Vì vậy chưa có clean held-out guarantee. Overlap không giải thích score thấp hơn; nó có thể làm đánh giá thuận lợi hơn, và không chứng minh tác giả có cùng overlap.

## 4. Những phép đo training bổ sung nói được gì?

| Quan sát | Suy luận hợp lý | Không đủ để kết luận |
|---|---|---|
| Fixed train NLL2,972→2,197(best)→2,188(last), validation không vượt best sau3000 | Model vẫn cải thiện objective trên probe trong khi benchmark không tăng tương ứng | Nguyên nhân chính xác là overfit/data shift/auxiliary nào |
| Token/task pre entropy giảm, gate aggregate effective experts vẫn5–7ởsampled snapshots | Routing chắc chắn hơn, chưa thấy aggregate chỉ dùng1expert trong các snapshot đó | Có specialization đúng nghĩa hoặc không có collapse trên mọi task |
| Median aux/LM norm≈3,43trên task-router tensor subset; cosine có âm ởmột số steps | Auxiliary có thể ảnh hưởng mạnh một số nhóm; đáng kiểm tra sensitivity | Auxiliary gây ra16,43điểm gapOBQA |
| Gate_proj layer27CKA≈0,762(best), rank≈3,66(last), khác layer0/12 | Các layer có similarity/spectrum khác nhau | Redundancy/collapse là xấu hoặc là rootcause; rankbest không được đo |
| Mixture AMI probe≈0,086ởbest; task-label MI chỉ6rows/2labels | Có ít association trên fixed train probe | Tái lập MMLU57unseen-task separation/Figure4 |
| Neutral prefix đổi top2pair≈5,27%, dropfirstline≈21,09%ởbest | Task encoder nhạy với một số thay đổi input | Decoder/test accuracy sẽ đổi tương ứng; dropfirstline giữ nguyên nghĩa |
| One-router ΔNLL nhỏ trên8train examples | Can thiệp cục bộ có hiệu ứng nhỏ trong phép đo hẹp đó | Token/task branches không quan trọng cho toànmodel |
| OBQA ECE≈0,0709, mean confidence71,03%, accuracy66,8% | Có calibration gap trên scored answer options | Temperature scaling có thể khôi phục accuracypaper; argmax không tự đổi dưới positive scalar temperature |

Chi tiết mọi số đo và scope ở [training diagnostics](AUTHOR_TRAINING_DIAGNOSTICS.md). Các measurement này hữu ích để định hướng nghiên cứu nhưng chưa tạo một causal explanation đóng kín cho OpenBookQA.

## 5. Xếp thứ tự các giả thuyết

1. **Ưu tiên: processed training distribution/protocol không được khôi phục đủ.** Có xác nhận tác giả không còn data, thông tin final200k+chưa rõ, template exposure khác test và sampled prefixes chưa đối chiếu được. Đây là lý do ưu tiên điều tra, không phải ước lượng causal effect.
2. **Prompt role và supporting facts/answer format.** Code train user, evaluator human; FLAN nhiều fact-conditioned/text targets. Cần cùng checkpoint, cùng validation, đổi một yếu tố mỗi lần. Chưa chạy các counterfactual đó.
3. **Auxiliary/router dynamics và khác biệt số học.** Có gradient/layer evidence; chưa có paired lambda/mode tests. Không tự sửa loss để ép khớp bảng.
4. **Seed và subset variation.** Một seed không đo variance; không có bằng chứng chạy5seeds sẽ bù16,43điểm.
5. **Lỗi nhãn/padding/truncation đơn giản ở OpenBookQA.** Các kiểm tra hiện tại không hỗ trợ. Native fixed-option issue ởARC-E không giải thích OBQA luôn4options.

Mean test02cao hơn01, OpenBookQA315→334đúng:39câu được sửa,20câu đúng cũ trở thành sai,146câu cùng sai. Thay implementation có cải thiện nhưng không giải quyết hầu hết lỗi chung. Đây không phải pure implementation ablation vì precision/thứ tự training samples cũng đổi.

## 6. Những việc có thể phân định giả thuyết mà chưa cần retrain

Các bước dưới đây **chưa thực hiện**, không phải kết quả đã đo:

- Same-best-checkpoint validation-only factorial: role human/user × có/không supportingfact; giữ weights/dtype/batch/options và lưu paired predictions.
- So answer-letter logits với answer-text likelihood/generation trên validation, ghi rõ là diagnostic scorer khác native.
- Làm rõ mapping10M→final200k+, task/template policy và originalsplit handling với tác giả nếu tiếp tục reproduction; chưa gửi liên hệ/issue nào.
- Với nghiên cứu held-out sạch: original-train-only và decontaminate source/target/demonstrations, lưu manifests; coi là protocol mới, không tự thay scorecũ. Không tăng OBQA hoặc tune prompt trên test để ép Table2.

## 7. Kết luận có giới hạn

Run02 chưa tái lập accuracypaper, nhất là OpenBookQA. Model và scoring public đã được kiểm tra khá kỹ; final processed data/protocol vẫn là phần chưa khôi phục được. Evidence hỗ trợ nêu giới hạn reproduction và các giả thuyết có kiểm soát, không hỗ trợ một kết luận về tính hợp lệ của kết quả công bố. Kết quả gốc giữ nguyên và được công khai cùng measurement scope, source hashes và audit limitations.
