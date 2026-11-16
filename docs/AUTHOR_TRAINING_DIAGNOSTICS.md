# Diagnostics trong fine-tuning notebook02

Run `qwen2_author_base_seed42_v3`, best3000/last5000. [Kết quả test](../results/qwen2_author_base_seed42_v3.seed42.json), [aggregate diagnostics](../results/qwen2_author_base_seed42_v3.diagnostics.json). Các số dưới đây đọc từ logs của cùng một training run; không chạy thêm inference hoặc huấn luyện để tạo summary. JSON có SHA256/member của từng log nguồn; [script tổng hợp](../scripts/summarize_author_measurements.py) chỉ đọc ZIP và xuất aggregate, không chứa training text, API keys hoặc weights.

## Phạm vi quan sát

| Loại | Coverage thực tế |
|---|---|
| Routing | 32routers; layers0/4/8/12/16/20/24/27; q_proj/o_proj/gate_proj/down_proj; mỗi50steps và một số early steps |
| Expert outputs | 12adapters; layers0/12/27; q_proj/o_proj/gate_proj/down_proj; mỗi1000steps; tối đa32tokens mỗi hook |
| Gradient LM–aux | 12tensors tổng cộng,6nhóm; steps1/10 và mỗi500steps; không phải full-model gradient |
| Expert spectra | 8experts/adapter; chỉ có steps2000/4000/5000 |
| Fixed train probe | 32deduplicated TRAIN examples; source≤256, target≤64; steps0/1000/2000/3000/4000/5000 |
| Task-router probe | 16task routers trong số32selected routers;4mixture labels trên32rows |
| Task-label MI support | Chỉ6rows thuộc2task labels lặp đủ≥2; không đại diện MMLU57tasks |
| One-router intervention | 8train-probe rows, layer12q_proj/o_proj, steps2000/4000,12records |
| Calibration | Cùng answer-option logits của evaluation tại selected best; không fit nhiệt độ/threshold |

## 1. Training objective và fixed-probe learning

| Step | Fixed train probe NLL |
|---:|---:|
| 0 | 2,971935 |
| 1000 | 2,269607 |
| 2000 | 2,221927 |
| 3000 — best | 2,196801 |
| 4000 | 2,194759 |
| 5000 — last | 2,187680 |

NLL là unsmoothed target-token-weighted trên cùng probe32rows, không phải perplexity/accuracy của benchmark. Nó tiếp tục giảm sau best trong khi mean validation không vượt best ở3000. Điều này hỗ trợ nhận xét train objective và chất lượng held-out không đồng biến hoàn toàn, chưa xác định nguyên nhân là overfitting, distribution shift hay auxiliary loss.

`train/lm_loss` trong history là mean của3microbatches để hiển thị, thay đổi theo batch. `train/total_loss` là display mean+lambda×rawaux; `train/backward_objective_sum` mới mô tả tổng backward không chia3 của LM/token và task auxiliary riêng. Không so hai scalar đó như cùng một objective scale.

![Training/validation](../results/figures/author_seed42/01_training_validation.png)

## 2. Routing certainty, balance và utilization

Mean không trọng số qua selected router records ở mỗi snapshot:

| Số đo | Step1 | Best3000 | Last5000 |
|---|---:|---:|---:|
| Token-pre mean entropy,28routers | 2,020940 | 1,062784 | 0,986559 |
| Task-pre mean entropy,16routers | 1,928605 | 0,775868 | 0,740797 |
| Gate-all mean entropy,32routers | 0,692721 | 0,669317 | 0,666917 |
| Gate effective experts | 5,971631 | 5,621057 | 6,498813 |
| Gate second weight mean | 0,490563 | 0,413104 | 0,408004 |

Entropy dùng nats. Gate top2 có tối đa ln2≈0,6931entropy; token/task pre có tối đa ln8≈2,0794. Không so hai loại entropy như cùng support. Effective experts=exp(entropy của mean gate), biểu diễn đa dạng aggregate routing trên batch, không phải số experts bật trên token; top-k vẫn2.

Gate_proj tại best3000:

| Layer | Gate mean entropy | Effective experts |
|---:|---:|---:|
| 0 | 0,671523 | 5,445761 |
| 4 | 0,655488 | 5,256357 |
| 8 | 0,660869 | 5,257601 |
| 12 | 0,655913 | 4,702411 |
| 16 | 0,679232 | 6,268202 |
| 20 | 0,685119 | 6,576336 |
| 24 | 0,675416 | 5,597385 |
| 27 | 0,649261 | 4,934321 |

Trong snapshots best/last, gate-all unselected expert fraction=0trung bình ở32routers, nghĩa là mỗi router đã chọn đủ8experts ít nhất một lần trong batch được quan sát. Không chứng minh không có dead experts ở task khác hoặc suốt run. Training batches khác nhau giữa steps; không gọi đường này là fixed-input causal layer experiment.

![Selection fractions tại best-observation](../results/figures/author_seed42/04_utilization_gate_all.png)

## 3. Gradient alignment và relative update

Tổng hợp12scheduled observations/group; cosine null khi một norm bằng0 được bỏ khỏi mean. Weighted aux đã nhân lambda0,003; ratios không phải raw aux/LM loss ratio.

| Nhóm tensor | Cosine âm / valid | Mean cosine | Median weighted-aux/LM norm |
|---|---:|---:|---:|
| Token router | 6/11 | -0,013178 | 0,832478 |
| Task router | 4/11 | 0,012981 | 3,427621 |
| Task encoder | 5/11 | 0,004758 | 1,260865 |
| A | 3/11 | 0,111622 | 0,016180 |
| B | 5/12 | 0,024356 | 0,012883 |
| Hybrid alpha | 5/11 | -0,041584 | 0,007363 |

Mỗi group chỉ2tensors; danh sách đầy đủ nằm trong JSON. Task-router ratio>1 trên subset là lý do hợp lý để kiểm tra sensitivity của auxiliary, **không chứng minh auxiliary làm OpenBookQA kém**. Batch/task khác nhau và không có ablation lambda trên cùng seed/data. 1260relative-update records cũng chỉ thuộc representative tensors; denominator0được ghi null. Step1cóLR0do warmup nên update0là bình thường.

![Gradient diagnostics](../results/figures/author_seed42/06_gradient_conflict.png)

## 4. Expert similarity, cancellation và rank

Tại step3000, gate_proj; mỗi module lấy mean3hook observations,32tokens/observation, off-diagonal entries của8×8expert matrix:

| Layer | Cosine | Linear CKA | Cancellation ratio |
|---:|---:|---:|---:|
| 0 | 0,065461 | 0,163743 | 0,617271 |
| 12 | 0,059047 | 0,168890 | 0,749951 |
| 27 | 0,368090 | 0,761912 | 0,563942 |

Clean expert outputs bỏ dropout/scaling để quan sát cấu trúc BA; cosine/CKA không phải similarity của task semantics hoặc actual gated residual. Cancellation ratio so norm gated sum với sum norm gated contributions theo code telemetry; batch nhỏ, không suy rộng toàn corpus. Không có zero-output experts trong các records này, nhưng không đồng nghĩa mỗi expert hữu ích cho accuracy.

Effective rank entropy-based của singular spectrum BA, mean8experts tại **last5000**: gate_proj layers0/12/27 lần lượt6,956784/6,507772/3,660445 trên rank8. Không có spectrum snapshot tại best3000; steps2000/4000chỉ là trước/sau best, không nội suy thành best. BA norms trong JSON chưa nhân LoRA scaling. Rank thấp hơn có thể là cấu trúc tập trung, không tự động là collapse hoặc lỗi.

## 5. Task association và input sensitivity

Fixed32train examples, mean16task routers: mixture AMI0,012879(step0)→0,086355(best)→0,085614(last). Tăng so baseline nhưng vẫn là association trên probe đã thấy, không có significance test, không đủ để nói task specialization/unseen generalization. Task-label MI chỉ còn6rows/2labels sau support filtering, không phải57MMLUtasks.

Tại best3000:

| Perturbation | Mean JS, nats | Mean top2pair-change fraction |
|---|---:|---:|
| Prepend neutral | 0,004636 | 0,052734 |
| Drop first line | 0,105469 | 0,210938 |

Đây là task-encoder-only sensitivity. Không đo decoder accuracy dưới perturbation. Bỏ dòng đầu có thể xóa nội dung quan trọng nên không phải phép thử invariance giữ nguyên nghĩa.

## 6. Ablations thực có và những phần chưa có

12records tại steps2000/4000, mỗi lần can thiệp một router layer12q_proj hoặc o_proj,8train rows. Chỉ3modes: drop_second, drop_second_renorm, uniform_selected. ΔNLL nằm trong[-0,0005768; +0,0002139], chưa đủ kết luận tác động toàn model hoặc OpenBookQA accuracy.

Config có token_only/task_only và layer20, nhưng max_routers=2chọn hai layer12routers trước; đây là token routers, nên hybrid-branch modes được skip. **Chưa có measured causal ablation token-vs-task trên hybrid layer**. Ghi rõ thiếu coverage thay vì coi cả5modes đã đo.

## 7. Calibration và tài nguyên

OpenBookQA test tại selectedbest: option NLL0,850274; Brier0,452542; ECE0,070872; mean confidence0,710313so accuracy0,668. ECE là weighted bin-wise absolute gap, không phải đơn giản mean confidence−accuracy.15bins,500eligible/0excluded; conditional softmax trên4answer letters, không full-vocabulary confidence và không fit calibration trên test.

![Calibration và rank](../results/figures/author_seed42/07_calibration_rank.png)

5000steps: training29066,946s≈8,074h; validation2454,747s≈0,682h; tổng hai phần≈8,756h. Trung bình5,813389s/update; peak allocated55,518325GiB, reserved quan sát61,666016GiB. Không gồm setup/baseline/test/checkpointIO. In-step tracking observation đã nằm trong training_seconds, không cộng123,458sđó thêm một lần nữa; after-update tracking34,402sghi riêng. Không có run GPU đối chứng tắt tracking để đo overhead nhân quả.

## Phân biệt quan sát và diễn giải

Đã đo model học probe, routing chắc chắn hơn, gradient có alignment/conflict, các layer có spectrum/similarity khác nhau. Các số này không khép kín nguyên nhân của gap16,43điểm OpenBookQA. [Tài liệu suy luận và upstream history](OPENBOOKQA_EVIDENCE_AND_REASONING.md) chỉ ra evidence mạnh/yếu và các giả thuyết chưa được kiểm chứng. Không cần training run mới để tái tạo bảng summary từ artifacts đã có.
