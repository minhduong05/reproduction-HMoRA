"""Build the readable, self-contained notebook from versioned project sources."""
from pathlib import Path
import hashlib
import json
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(textwrap.dedent(text).strip()))


md(r'''
# HMoRA: tái lập paper trên Google Colab Pro+

**Notebook 01 - thí nghiệm gốc Qwen2-1.5B, HMoRA w/o LW và HMoRA w LW, kèm tracking ngay trong fine-tuning.**
Ngôn ngữ giải thích: tiếng Việt. Toàn bộ mã model, data, train, eval, checkpoint và kiểm thử nằm ngay trong notebook.
Không cần repository riêng này để chạy; không dùng `dataset/example_data.parquet` để thay cho FLAN.

Nguồn chính: paper ICLR 2025, *HMoRA: Making LLMs More Effective with Hierarchical Mixture of LoRA Experts*,
file `3690_HMoRA_Making_LLMs_More_Ef.pdf` (22 trang), và
[repository tác giả tại commit đã khóa](https://github.com/LiaoMengqi/HMoRA/tree/71b45b63f58a7ca30d1ec834174eeca16587a694).
Paper SHA256: `DECC68794EB6A5316318313AA2EB806B5DE38A9462146013645C24C117F01EF1`.

**Mục tiêu hiện tại:** chạy **một seed 42 cho mỗi phương pháp**, so sánh 7 benchmark với các số tham chiếu Table 2;
đọc hiểu công thức và thử riêng bốn thiết kế lightweight theo Appendix C / Table 10.
Đây là **tái dựng có truy vết**, chưa phải bằng chứng đã tái lập accuracy. Tác giả chưa công bố indices của
10M FLAN, indices benchmark, 5 seeds và toàn bộ cấu hình cuối; paper và code public còn khác nhau.
Không có cách trung thực để bảo đảm từ trước rằng output sẽ bằng paper đến từng chữ số.

Đọc hướng dẫn `HUONG_DAN_HMoRA_COLAB.md` trước lượt chạy tính phí.
''')

md(r'''
## 1. Chọn đúng nghĩa “train từ đầu” và đúng protocol

Paper **fine-tune pretrained base `Qwen/Qwen2-1.5B`**, không pretrain một LLM ngẫu nhiên,
không dùng `Qwen2-1.5B-Instruct`, không QLoRA 4-bit. Ta khởi tạo mới adapter/router/task encoder cho từng run,
đóng băng backbone, rồi train trên một population **10.000.000 mẫu FLAN v2**.

Section 4 đặt tối đa **10.000 optimizer steps**, effective batch 12, nên tối đa 120.000 lượt mẫu/run;
không phải duyệt hết 10M mẫu một epoch. Đổi sang train hết 10M mẫu sẽ đổi thí nghiệm.
Eval validation sau mỗi 200 optimizer steps; early stop sau **10 lần eval liên tiếp** không tăng mean accuracy.
Chỉ sau khi kết thúc chọn checkpoint mới đánh giá test. Paper báo trung bình 5 lần train;
theo ngân sách hiện tại, notebook chỉ chạy **seed 42**, không tính mean/std qua nhiều seeds và không tuyên bố tương đương trung bình paper.

Mặc định giữ thông số paper. Các quyết định paper không nói đủ được gắn nhãn **tái dựng** ở bảng sau;
không lấy Quick Start README làm bằng chứng cho Table 2.
''')

md(r'''
## 2. Cell cấu hình DUY NHẤT

Sửa các giá trị ở cell kế tiếp; các cell sau lấy từ `CONFIG`.
`methods` mặc định lên kế hoạch hai phương pháp × một seed = **2 runs**: Base seed42 → Lightweight seed42.
`max_runs_per_session=2` cho phép một lần **Run all** chạy tuần tự cả hai; nếu Colab ngắt, chạy lại để resume/bỏ qua run đã xong.
Không đổi config của run đang resume; khi thử protocol mới, đổi `experiment_id`.

`semantics="paper"` dùng công thức paper. `semantics="official"` là một **thí nghiệm nhạy cảm riêng**:
dùng hành vi module public nhưng vẫn lịch train paper; không phải sao chép lệnh Quick Start.
Nếu chọn `official`, đổi `scaling="rslora"`, `experiment_id` và đọc phần khác biệt trước khi chạy.
''')

code('''
CONFIG = {
    # Build 2026-11-09-expert-memory-v2: chunked CE + pure sparse-expert recomputation.
    # Điều phối Colab, không phải siêu tham số paper.
    "experiment_id": "qwen2_paper_v1",
    "work_dir": "/content/hmora_paper",
    "drive_dir": "/content/drive/MyDrive/HMoRA_reproduction",
    "mount_drive": True,
    "max_runs_per_session": 2,
    "resume": True,
    "methods": ["hmora_base", "hmora_light"],
    # Chỉ một seed theo ngân sách người dùng; 42 là lựa chọn tái dựng, không phải seed tác giả công bố.
    "seeds": [42],
    "dataset_seed": 42,  # GIỮ CỐ ĐỊNH cho mọi phương pháp/training seed.
    "benchmark_seed": 42,
    "run_upstream_parity": False,
    "audit_task_names": False,
    "upstream": {"url": "https://github.com/LiaoMengqi/HMoRA.git",
                 "commit": "71b45b63f58a7ca30d1ec834174eeca16587a694"},
    "model": {"name": "Qwen/Qwen2-1.5B",
              "revision": "8a16abf2848eda07cc5253dec660bf1ce007ad7a"},
    # BF16 là lựa chọn chạy Colab, precision không được paper nêu đủ.
    "precision": "bf16",
    "adapter": {
        "rank": 8, "experts": 8, "dropout": 0.1, "routing": "topk", "top_k": 2,
        "use_task": True, "task_only": False, "epsilon": 4.0, "mu": -2.0,
        "beta_low": 0.2, "beta_high": 0.8, "semantics": "paper",
        # Paper ví dụ l=0..L, code dùng last index: 0..27 chia 27.
        "layer_denominator": "last_index", "aux": "cgjs", "task_aux": "inherit",
        "gamma_b": 1.0, "gamma_c": 0.4, "task_gamma_b": None, "task_gamma_c": None,
        "aux_weight": 0.003, "hydra": False, "share_qkv": False, "share_up_gate": False,
        "single_modules": [],
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "scaling": "none", "lora_alpha": 8.0, "task_heads": 16, "task_layers": 1, "eta_b": 1.0,
    },
    "data": {
        "dataset": "sordonia/flan-10k-flat",
        "revision": "b705fa3a8752f0e887746a2583e827ee01fb06d4",
        "rows": 10_000_000,
        "mixture": {"T0-SF": 0.525, "Muffin": 0.315, "SNI": 0.104, "CoT": 0.056},
        "split_train_only": False,
        "max_source_length": 1024, "max_target_length": 512,
        "train_prompt": "qwen_user", "eval_prompt": "official_eval_human",
        "benchmark_revisions": {
            "mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
            "mmlu_pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
            "arc_c": "210d026faf9955653af8916fad021475a3f00453",
            "arc_e": "210d026faf9955653af8916fad021475a3f00453",
            "openbookqa": "388097ea7776314e93a529163e0fea805b8a6454",
            "swag": "dc48148372b3853a9c7bae7bb06c161b46d8364a",
            "commonsenseqa": "94630fe30dad47192a8546eb75f094926d47e155",
        },
    },
    "training": {
        "implementation": "paper", "lr": 2e-5, "warmup_steps": 500,
        "scheduler": "constant_with_warmup", "weight_decay": 0.01,
        "adam_betas": [0.9, 0.999], "adam_epsilon": 1e-8,
        "batch_size": 4, "accumulation_steps": 3, "max_steps": 10_000,
        "eval_every": 200, "patience": 10, "label_smoothing": 0.1,
        "max_grad_norm": 1.0, "eval_batch_size": 4, "log_every": 10,
        "save_every": 200,
    },
    "wandb": {"enabled": True, "project": "hmora-paper-reproduction",
              "entity": None, "mode": "online"},
    # Mỗi hàng là một thí nghiệm độc lập từ Base, không cộng dồn hàng trước.
    "variants": {
        "hmora_base": {},
        "hmora_light": {"hydra": True, "share_qkv": True, "share_up_gate": True,
                        "single_modules": ["o_proj", "down_proj"], "eta_b": 2.0},
        "router_sharing_only": {"share_qkv": True, "share_up_gate": True},
        "single_lora_only": {"single_modules": ["o_proj", "down_proj"]},
        "hydra_only": {"hydra": True},
        "hydra_plus_1.2": {"hydra": True, "eta_b": 1.2},
        "hydra_plus_1.4": {"hydra": True, "eta_b": 1.4},
        "hydra_plus_1.6": {"hydra": True, "eta_b": 1.6},
        "hydra_plus_1.8": {"hydra": True, "eta_b": 1.8},
        "hydra_plus_2.0": {"hydra": True, "eta_b": 2.0},
        # LoRA+ riêng để học tác động LR: paper KHÔNG có hàng riêng này ở Table 10.
        "loraplus_only_extra": {"eta_b": 2.0},
        "lora_r8": {"use_task": False, "aux": "none", "scaling": "rslora",
                    "single_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
        "lora_r64": {"rank": 64, "use_task": False, "aux": "none", "scaling": "rslora",
                     "single_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
        "molora": {"use_task": False, "routing": "soft", "aux": "none", "scaling": "rslora",
                   "target_modules": ["gate_proj", "up_proj", "down_proj"]},
        "mixlora": {"use_task": False, "aux": "balance", "aux_weight": 0.01, "scaling": "rslora",
                    "single_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
        "hydralora": {"use_task": False, "routing": "soft", "aux": "none", "hydra": True, "scaling": "rslora"},
        "full_ft": {},
    },
    # Phiên bản vận hành được khóa; không phải toàn bộ môi trường A40 của tác giả.
    "packages": {"torch": "2.5.1", "transformers": "4.44.2", "tokenizers": "0.19.1",
                 "datasets": "2.21.0", "huggingface-hub": "0.25.2", "pyarrow": "17.0.0",
                 "numpy": "1.26.4", "pandas": "2.2.3", "safetensors": "0.5.3",
                 "PyYAML": "6.0.2", "tqdm": "4.67.1", "wandb": "0.27.0",
                 "protobuf": "6.33.5",
                 "pytest": "8.3.5", "matplotlib": "3.9.2", "scikit-learn": "1.5.2"},
}
''')

md(r'''
### 2.1 Nguồn của siêu tham số và cách tác giả lựa chọn

| Giá trị | Nguồn / mức chắc chắn |
|---|---|
| Qwen2 base 1.5B; rank 8; 8 experts; 7 projection modules | Sections 4, 4.1, 4.2 |
| Top-2; λ=0.003; γb=1; γc=0.4 | Sections 4.1-4.2 |
| ε=4; μ=-2; βlow=0.2; βhigh=0.8 | Section 4.2, Appendix B/E.5 |
| ηB=2 khi kết hợp lightweight | Section 4.2, Table 10 |
| LR 2e-5; warmup 500; AdamW | Appendix E.3 |
| Dropout 0.1 ở router/expert/task encoder; label smoothing 0.1 | Appendix E.3, code public |
| Effective batch 12; source 1024; target 512 | Appendix E.3 |
| Microbatch 4 × accumulation 3 | Appendix E.6 nêu trực tiếp cho đo hiệu năng lightweight; dùng chung ở đây |
| Task encoder 1 layer; 16 heads; FFN 2d; `?` initialization | Section 3.2, Appendix E.3 |
| ≤10k steps; eval/200; patience 10; best mean 7; 5 repetitions | Section 4 |
| Scheduler constant sau warmup | Code public; paper chỉ nêu giai đoạn warmup |
| AdamW WD=.01, betas=(.9,.999), eps=1e-8; clip norm=1 | Tái dựng/default; paper không công bố đủ |
| BF16 compute, frozen backbone BF16, trainables FP32 | Lựa chọn vận hành; không khẳng định giống tác giả |
| Một training seed 42; sampling với hoàn lại; benchmark indices | Chọn theo ngân sách hiện tại; tái dựng, được lưu manifest |
| Prompt `user` khi train, `human` khi eval | Formatter trong code public; paper không nêu prompt đầy đủ |
| Không nhân scaling ở HMoRA (`scaling=none`) | Eq. 3; code public khác, xem phần 4 |
| Baseline LoRA scaling alpha/sqrt(r), alpha=8 | Tái dựng theo code public; không có best config baseline của tác giả |

**Tác giả chọn như thế nào?** E.4 thử γc ∈ {0,.2,.4,.6,.8}, cố định γb=1, γc≈.4 tốt nhất.
E.5 so các α hằng và phân cấp; cấu hình chính ε=4, μ=-2 theo Section 4.2 và hàng tốt nhất Table 9.
E.6 thử Hydra LoRA+ với ηB∈{1.2,1.4,1.6,1.8,2}; “All” dùng 2.
Không có mô tả search space đầy đủ cho LR/WD/seeds/baselines. Không được gọi các default trên là best được tác giả công bố.
Đoạn kết E.5 ghi ε=0, μ=-2 trái với bảng; bảng còn có `-.135` tại α≈.2. Notebook theo Section 4.2,
không dùng các dòng có dấu hiệu lỗi đánh máy để đổi cấu hình chính.
''')

md('''
## 3. Cài môi trường và tạo thư mục làm việc

Chọn **GPU runtime, ưu tiên A100 có BF16 và nhiều VRAM**. Paper dùng A40;
Colab Pro+ không bảo đảm loại GPU hay thời lượng. Nếu GPU thiếu bộ nhớ, xem hướng dẫn trước khi đổi microbatch.
Cell này dùng Python 3.10-3.12 với stack đã khóa. Cài lần đầu có thể cần **Restart session**,
sau đó chạy lại từ cell cấu hình. Không bật gradient checkpointing của backbone vì router có cache.
**Chọn Runtime → Change runtime type → Runtime Version = 2026.07**, GPU A100, rồi Save.
Runtime 2026.07 dùng Python 3.12; không chọn Latest/2026.10 (Python 3.13).
Nếu không thấy dropdown, mở Tools → Command palette → `Change runtime version` khi đã kết nối.
Xem [danh sách runtime chính thức](https://research.google.com/colaboratory/runtime-version-faq.html).
''')

code('''
import importlib.metadata as metadata
import os, sys, subprocess
from pathlib import Path

if not (3, 10) <= sys.version_info[:2] <= (3, 12):
    raise RuntimeError(
        f"Python hiện tại: {sys.version.split()[0]}. Stack cần Python 3.10-3.12. "
        "Chọn Runtime > Change runtime type > Runtime Version = 2026.07 (Python 3.12), "
        "giữ GPU A100 rồi Save/kết nối lại. Hoặc Command palette > Change runtime version. "
        "Sau đó chạy lại từ CONFIG. Không xóa kiểm tra này hoặc tự nâng thư viện."
    )
def installed(name):
    try:
        return metadata.version(name).split("+")[0]
    except metadata.PackageNotFoundError:
        return None
needed = {k: v for k, v in CONFIG["packages"].items() if installed(k) != v}
already_imported = any(k in sys.modules for k in ("torch", "numpy", "transformers", "datasets"))
if needed:
    # Các gói vision/audio có thể phụ thuộc torch khác phiên bản; notebook không dùng chúng.
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchvision", "torchaudio", "torchtext"], check=True)
    if "torch" in needed:
        subprocess.run([sys.executable, "-m", "pip", "install", "torch==" + CONFIG["packages"]["torch"],
                        "--index-url", "https://download.pytorch.org/whl/cu124"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install"] +
                   [f"{k}=={v}" for k, v in CONFIG["packages"].items() if k != "torch"], check=True)
    if already_imported:
        raise RuntimeError("Cài xong. Chọn Runtime > Restart session rồi chạy lại từ CONFIG.")
WORK = Path(CONFIG["work_dir"])
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
for folder in ["hmora", "tests", "docs", "configs"]:
    (WORK / folder).mkdir(exist_ok=True)
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
print("Working directory:", WORK)
print("Notebook build: 2026-11-09-expert-memory-v2")
''')

md(r'''
## 4. Đọc kiến trúc và hiểu khác biệt paper/code

Với một projection, backbone cho $XW$; adapter cộng thêm
$\sum_{i=1}^{8}g_i(XA_iB_i)$. $A_i$ khởi tạo ngẫu nhiên, $B_i=0$ để output ban đầu giữ nguyên backbone.
Chỉ adapter, router và task encoder được cập nhật.

Task encoder nhận **source gốc**, không chứa target; nối embedding `?` học được, lấy hidden state tương ứng
làm $H_{task}$. Token router nhìn từng hidden state của cả prompt và target khi teacher forcing.
Hybrid trộn $g=\alpha(l)g_{task}+(1-\alpha(l))g_{token}$ với
$\alpha(l)=\sigma(-\epsilon+2\epsilon l/L+\mu)$, rồi chọn top-2.
Theo Eq. 15, đây là **softmax hai lần**: softmax logits → giữ top-k probabilities → softmax lại.
Không thay bằng chia tổng hai xác suất lớn nhất.

Auxiliary tính **riêng cho từng token router và task router**, không tính thay thế trên gate hybrid:

$$H_m=H(\operatorname{mean}_n p_n),\quad H_p=\operatorname{mean}_n H(p_n)$$
$$L_{aux}=\frac{\max\{(\gamma_b-\gamma_c)\log e-\min(H_m,\gamma_b\log e)+\max(H_p,\gamma_c\log e),0\}}{\log e}.$$

LM loss bỏ prompt/padding (`-100`), có label smoothing; loss tổng theo Eq. 13.
Task auxiliary được tính lại trên **12 sources của effective batch**; tính riêng mỗi source sẽ làm mất ý nghĩa cân bằng.
Token auxiliary vẫn theo từng microbatch, nên đổi 4×3 thành 1×12 **không tương đương tuyệt đối**.

| Khía cạnh | Mặc định `paper` | `official` module sensitivity |
|---|---|---|
| α ở layer hybrid | Cố định theo Eq. 8 | Parameter logit học được |
| Certainty floor | max(mean entropy, floor), Eq. 11 | mean(max(entropy từng mẫu, floor)) |
| Adapter scaling | 1 theo Eq. 3 | Cần chọn `rslora`: alpha/sqrt(r) |
| Task encoder position/padding | Sinusoidal từ 0; right padding | Lấy đuôi bảng 5000; left padding |
| Expert execution | Dispatch tokens được chọn | Project tất cả expert, gate ở rank channels |
| Evaluation input | Giới hạn 1024; options theo từng hàng | Public evaluator không truncate; số options cố định theo benchmark |

Runner notebook luôn dùng source≤1024, target≤512 và backward loss/accumulation như protocol paper.
Lệnh README còn dùng tổng source+target≤1024 và backward **không chia** accumulation, LR5e-5,
ε2/μ0/γb.98/γc.5/λ.005/ηB1.2; script khác lại train 5 task thay FLAN.
Vì vậy “module official + lịch paper” phải báo cáo là một sensitivity run riêng.

Các cell `%%writefile` bên dưới vừa là **mã nguồn có thể học trực tiếp**, vừa tạo module cho các cell train.
Không chạy import từ một project khác cùng tên `hmora`.
''')

SOURCE_NOTES = {
    'config.py': ('5.1 Cấu hình adapter có kiểm tra hợp lệ', 'Đọc `AdapterConfig`: mọi cờ của lightweight và routing có ý nghĩa riêng.'),
    'losses.py': ('5.2 LM loss, entropy và CGJS', 'Đọc `cgjs_loss`, đối chiếu vị trí clamp trong Eq. 11 và nhánh official. Padding không tham gia entropy. LM cross-entropy chỉ lấy target hợp lệ, chia từng 128 token, cộng tổng rồi chia tổng số target; CE được recompute khi backward để giảm VRAM. Không checkpoint backbone/router; giữ batch 4×3 và label smoothing 0.1. Loss/gradient được đối chiếu với CE toàn tensor trên CPU, chưa xác nhận peak VRAM trên A100.'),
    'routing.py': ('5.3 Token, task và hybrid router', 'Đọc `layer_alpha`, `topk_gate` và cache gate. Shared router phải dùng cùng dropout/gate và chỉ cộng auxiliary một lần.'),
    'adapters.py': ('5.4 LoRA expert và Hydra', 'Single LoRA có một cặp A/B; Hydra dùng A chung giữa experts **trong cùng projection**, B vẫn riêng. Q/K/V chỉ chia router, không chia A/B. Build expert-memory-v2 dùng non-reentrant checkpoint cho hàm sparse_expert_delta thuần toán học để không giữ tensor output lớn của từng expert trên mọi layer. Dropout và router chạy đúng một lần bên ngoài hàm này; không checkpoint backbone/router. Forward/gradient/RNG được đối chiếu trên CPU FP32 và BF16 autocast; chưa có số đo peak VRAM sau sửa trên GPU. Chi phí thời gian/VRAM vì thế không so trực tiếp với paper mà không ghi rõ triển khai.'),
    'model.py': ('5.5 Task encoder và ghép vào Qwen2', 'Đọc `TaskEncoder`, `HMoRA.set_tasks`, `counts`. Embedding backbone đóng băng, task embedding được học. Không merge MoE adapter thành một LoRA cố định.'),
    'data.py': ('6.1 Prompt, tokenizer, label mask', 'Đọc `SFTCollator`: prompt và target có budget riêng; thêm EOS trong budget target; task input chỉ source. `prepare_flan` cũ trong file này không được runner notebook gọi; notebook dùng chỉ mục Arrow ở cell sau.'),
    'colab_data.py': ('6.2 Population FLAN đầy đủ và chỉ mục 10M', 'Nguồn được tải đầy đủ dưới dạng Arrow memory-map; scan toàn metadata, lấy đúng quotas với hoàn lại, shuffle và lưu chỉ mục int64. Chỉ mục 10M tương đương population 10M hàng nhưng không sao chép toàn văn 10M lần.'),
    'benchmarks.py': ('7.1 Xây 7 benchmark theo Table 7', 'Formatter đối chiếu code tác giả, subsets tái dựng bằng seed cố định. MMLU/MMLU-Pro macro theo subject/category; SWAG/CommQA dùng validation có nhãn, chia disjoint.'),
    'evaluate.py': ('7.2 Đánh giá bằng logits đáp án', 'Zero-shot letter logits A-J, argmax theo options; không chấm sinh tự do hay dùng lm-eval default. Lấy token cuối không-padding, không để pad quyết định đáp án.'),
    'checkpoint.py': ('8.1 Lưu đúng trainable tensors', 'Safetensors lưu adapter/router/task encoder; tokenizer và base model revision nằm trong metadata. Full FT sẽ lưu toàn bộ backbone nên tốn nhiều dung lượng hơn.'),
    'train.py': ('8.2 Load model và chia optimizer groups', 'Notebook tái sử dụng `build_model`, `precision_context`, `parameter_groups` từ file này. Hàm `train` cũ không được gọi; runner có W&B/resume ở cell tiếp theo. LoRA+ chỉ nhân LR của tensor B.'),
    'colab_runtime.py': ('8.3 Runner Colab, W&B và resume', 'Đọc `train_colab`: microbatch → LM/token backward → task auxiliary trên effective batch → optimizer → validation → checkpoint. Checkpoint chứa optimizer, scheduler, Python/NumPy/Torch/CUDA RNG và cursor; pointer chỉ công bố sau khi ghi đủ file.'),
    'telemetry.py': ('8.4 TRACKING — một cell cấu hình và thu số đo trong cùng lượt fine-tuning', '''Sửa **TRACKING_CONFIG ngay đầu cell kế tiếp trước khi bắt đầu train**. Runner tự gọi tracker; không cần notebook thứ hai, không chạy lại fine-tuning để lấy logs.

Mặc định: routing mỗi 50 updates và các bước sớm; gradient LM–auxiliary trên một tập tensor đại diện mỗi 500 updates; expert output/CKA và probe cố định mỗi 1000; effective rank và can thiệp top-2/hybrid mỗi 2000. Các phép đo cuối cũng chạy khi kết thúc nếu đã bật. Đặt từng `*_every=0` để tắt loại đo đó trước run đầu. Early steps có danh sách riêng.

Routing đọc từ forward đang train, loại padding và tách prompt/target; gradient LM–aux dùng `autograd.grad` trên graph hiện tại, không ghi đè `.grad`. Probe/can thiệp ngắn chạy giữa updates trên model đang nằm trong GPU, **không cập nhật weights**, khôi phục RNG và train/eval modes. Có overhead GPU; tần suất và số mẫu được giới hạn, thời gian được log. Không hứa tracking hoàn toàn miễn phí.

Probe mặc định là 32 ví dụ TRAIN cố định, deduplicate source/target và cân bằng mixture khi đủ nguồn. Nó phục vụ so cơ chế qua thời gian, **không chứng minh unseen-task generalization**. MI chỉ tính trên labels có ≥2 mẫu và cần ≥2 labels; `available=False` nếu thiếu support. Task-input variants đo nhạy cảm của task router, không đo accuracy của decoder dưới paraphrase. Ablation giới hạn hai router và tám ví dụ mỗi mốc; ghi rõ có/không renormalize gate. Các thống kê trên tập nhỏ chỉ là bằng chứng thăm dò.

Mỗi run lưu `tracking/*.jsonl`, probe và metadata vào Drive; scalar metrics có prefix `tracking/` lên W&B cùng run train. Calibration NLL/Brier/ECE dùng logits của chính lượt validation sẵn có, không thêm forward validation. Không dùng test cho tracking trong khi train.'''),
}
files = ['hmora/__init__.py'] + ['hmora/' + x for x in SOURCE_NOTES]
for filename in files:
    if filename != 'hmora/__init__.py':
        title, body = SOURCE_NOTES[Path(filename).name]
        md('### ' + title + '\n\n' + body)
    code('%%writefile ' + filename + '\n' + (ROOT / filename).read_text(encoding='utf-8').rstrip())

md(r'''
## 9. Kiểm thử offline trước khi tải dữ liệu lớn

Các test tạo Qwen2 **rất nhỏ, ngẫu nhiên trên CPU** để kiểm tra công thức, gradient, zero-init,
không lộ target vào task encoder, label mask, shares, quotas, checkpoint và resume sau sự cố.
Đây không phải kết quả Qwen2-1.5B/FLAN. Test resume so toàn bộ tensor trainable của run bị ngắt với run liên tục.
''')
for filename in ['tests/test_core.py', 'tests/test_pipeline.py', 'tests/test_colab.py', 'tests/test_telemetry.py', 'tests/test_loss_memory.py', 'tests/test_adapter_memory.py']:
    code('%%writefile ' + filename + '\n' + (ROOT / filename).read_text(encoding='utf-8').rstrip())
code('''
subprocess.run([sys.executable, "-m", "pytest", "tests/test_core.py", "tests/test_pipeline.py", "tests/test_colab.py", "tests/test_telemetry.py", "tests/test_loss_memory.py", "tests/test_adapter_memory.py",
                "-q", "--junitxml=offline-tests.xml"], check=True)
''')

md('''
### 9.1 Tùy chọn: parity trực tiếp với các lớp từ repo tác giả

Bật `run_upstream_parity=True` trong CONFIG. Checkout đúng commit và so loss/gradient/logits
trên tiny model CPU; không cài/import package `hmora` từ checkout vào project của ta.
Test dùng AST để lấy class của tác giả, loại import phụ thuộc PEFT; toàn model CUDA/bf16 và lịch train chưa được chứng minh parity.
''')
for filename in ['tests/test_official_reference.py', 'docs/SOURCE_AUDIT.json',
                 'configs/official_readme.yaml', 'configs/official_run_train.yaml']:
    code('%%writefile ' + filename + '\n' + (ROOT / filename).read_text(encoding='utf-8').rstrip())
code('''
if CONFIG["run_upstream_parity"]:
    reference = WORK / "author_reference"
    if not (reference / ".git").exists():
        subprocess.run(["git", "clone", CONFIG["upstream"]["url"], str(reference)], check=True)
    subprocess.run(["git", "-C", str(reference), "checkout", "--detach", CONFIG["upstream"]["commit"]], check=True)
    os.environ["HMORA_UPSTREAM"] = str(reference)
    subprocess.run([sys.executable, "-m", "pytest", "tests/test_official_reference.py", "-q"], check=True)
else:
    print("Parity upstream optional: chưa chạy; không diễn giải test offline thành parity tác giả.")
''')

md(r'''
## 10. Kết nối Drive, Hugging Face và Weights & Biases

Qwen2-1.5B và các dataset được chọn là public; **HF token thường không bắt buộc**.
Nếu cần, thêm Colab Secret `HF_TOKEN` (read). W&B online cần Secret `WANDB_API_KEY`;
với cả hai secret, bật quyền truy cập vào sổ tay. Tạo HF token ở
[Settings → Access Tokens](https://huggingface.co/settings/tokens), chọn **Read**, đặt tên tùy ý
(ví dụ `hmora-colab`), copy token vào giá trị secret `HF_TOKEN`. Không cần quyền Write hay Inference API.
Notebook tự tải pretrained base `Qwen/Qwen2-1.5B` từ Hugging Face khi chuẩn bị/train model;
không cần tải weights về máy rồi upload lên Colab. Model public này thường tải được cả khi không có token.
W&B SDK 0.27.0 hỗ trợ key dài kiểu `wandb_v...`; không dùng pin 0.19.11 của bản notebook cũ.
Thêm `entity` trong CONFIG nếu dùng team. Không ghi key vào notebook, cell output, config hay artifact.
Nếu chưa có Secret, W&B hỏi key qua nhập ẩn. Notebook chỉ gửi metrics/config lên W&B,
không tự upload toàn bộ dữ liệu/checkpoints. Các checkpoint được lưu trực tiếp vào thư mục Drive riêng.
''')
code('''
import getpass, json, shutil
import torch, wandb
from hmora.config import write_json, AdapterConfig
from hmora.data import file_sha256

if CONFIG["mount_drive"]:
    from google.colab import drive
    drive.mount("/content/drive")
PERSIST = Path(CONFIG["drive_dir"])
PERSIST.mkdir(parents=True, exist_ok=True)
RUN_ROOT = PERSIST / CONFIG["experiment_id"]
RUN_ROOT.mkdir(exist_ok=True)
def secret(name):
    value = os.environ.get(name)
    if value:
        return value
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        return None
hf_key = secret("HF_TOKEN")
if hf_key:
    os.environ["HF_TOKEN"] = hf_key
    from huggingface_hub import login
    login(token=hf_key, add_to_git_credential=False)
if CONFIG["wandb"]["enabled"] and CONFIG["wandb"]["mode"] == "online":
    wandb_key = secret("WANDB_API_KEY") or getpass.getpass("WANDB_API_KEY (nhập ẩn): ")
    wandb.login(key=wandb_key, relogin=True)
    del wandb_key
del hf_key
assert torch.cuda.is_available(), "Cần chọn GPU runtime để train 1.5B."
assert CONFIG["precision"] != "bf16" or torch.cuda.is_bf16_supported(), "GPU này không hỗ trợ BF16; xem hướng dẫn."
assert CONFIG["training"]["batch_size"] * CONFIG["training"]["accumulation_steps"] == 12
assert CONFIG["data"]["mixture"] == {"T0-SF": .525, "Muffin": .315, "SNI": .104, "CoT": .056}
assert len(set(CONFIG["seeds"])) == len(CONFIG["seeds"])
assert len(CONFIG["seeds"]) == 1, "Notebook này được cấu hình để báo cáo một seed, không tổng hợp nhiều seeds."
assert all(x in CONFIG["variants"] for x in CONFIG["methods"])
write_json(RUN_ROOT / "notebook_config.json", CONFIG)
print({"GPU": torch.cuda.get_device_name(), "VRAM_GiB": torch.cuda.get_device_properties(0).total_memory / 2**30,
       "local_disk_free_GiB": shutil.disk_usage(WORK).free / 2**30, "results": str(RUN_ROOT)})
''')

md(r'''
## 11. Tải TOÀN BỘ FLAN và xây đúng population 10 triệu mẫu

Footnote 1 của paper trỏ tới [`sordonia/flan-10k-flat`](https://huggingface.co/datasets/sordonia/flan-10k-flat).
Tên “10k” không có nghĩa chỉ 10.000 hàng: nguồn public chứa khoảng 10,9 triệu hàng, nhiều shard parquet.
Cell này tải **toàn bộ train split vật lý** rồi đọc metadata trên tất cả hàng.
`task_source` map: P3→T0-SF, Flan2021→Muffin, NIv2→SNI, CoT→CoT.

| Mixture | Tỷ lệ Table 5 | Quota trên 10M |
|---|---:|---:|
| T0-SF | 52.5% | 5.250.000 |
| Muffin | 31.5% | 3.150.000 |
| SNI | 10.4% | 1.040.000 |
| CoT | 5.6% | 560.000 |

Không có original indices: ta lấy mẫu **có hoàn lại trong từng mixture**, đúng quota, shuffle,
lưu 10M chỉ số `int64` (~80 MB) cùng SHA256/revision/seed/pool counts. Sampling algorithm này là tái dựng,
có thể tạo hàng lặp; không gọi đây là 10M mẫu unique hay đúng danh sách tác giả.
Arrow và model cache ở đĩa cục bộ; chỉ index/manifest/benchmark/checkpoint giữ trên Drive.
Dự trù nhiều chục GB đĩa trống, kiểm tra thực tế; không cần đưa cả FLAN vào RAM.

`split_train_only=False` giữ metadata split như nguồn paper chỉ tới; train split vật lý chứa metadata khác nhau.
Đây không phải bảo đảm loại contamination. Không tự đổi sang lọc split/train/task sau khi nhìn test.
''')
code('''
from hmora.colab_data import prepare_index, IndexedFLAN
tag = f"flan-{CONFIG['data']['revision'][:8]}-n{CONFIG['data']['rows']}-s{CONFIG['dataset_seed']}-train{int(CONFIG['data']['split_train_only'])}"
FLAN_DIR = WORK / "data" / tag
FLAN_BACKUP = PERSIST / "datasets" / tag
if (FLAN_BACKUP / "flan.index.json").exists() and not (FLAN_DIR / "flan.index.json").exists():
    shutil.copytree(FLAN_BACKUP, FLAN_DIR, dirs_exist_ok=True)
FLAN_MANIFEST = prepare_index(FLAN_DIR, CONFIG["data"]["revision"], CONFIG["data"]["rows"],
                              CONFIG["dataset_seed"], CONFIG["data"]["split_train_only"])
shutil.copytree(FLAN_DIR, FLAN_BACKUP, dirs_exist_ok=True)
flan_info = json.loads(FLAN_MANIFEST.read_text())
assert sum(flan_info["mixture_quotas"].values()) == CONFIG["data"]["rows"]
# Sau khi khôi phục index từ Drive, bước này tải lại population nếu cache VM đã mất.
dataset_check = IndexedFLAN(FLAN_MANIFEST)
assert len(dataset_check) == CONFIG["data"]["rows"]
del dataset_check
print(json.dumps(flan_info, indent=2, ensure_ascii=False))
''')

md('''
### 11.1 Audit task names tùy chọn

Scan tên task của population nguồn, ghi những tên chứa từ khóa benchmark; đây chỉ là phát hiện dấu hiệu,
không đủ chứng minh có/không contamination. Không in hàng dữ liệu nhạy cảm lên W&B, không dùng kết quả audit để tune trên test.
''')
code('''
if CONFIG["audit_task_names"]:
    from collections import Counter
    from datasets import load_dataset
    names = Counter()
    metadata_ds = load_dataset(CONFIG["data"]["dataset"], revision=CONFIG["data"]["revision"],
                               split="train").select_columns(["task_name"])
    for batch in metadata_ds.iter(batch_size=65536):
        names.update(batch["task_name"])
    tokens = ("mmlu", "arc", "openbook", "swag", "commonsense")
    report = {k: v for k, v in names.items() if any(x in k.lower() for x in tokens)}
    write_json(RUN_ROOT / "task_name_audit.json", {"scope": "full source population, name heuristics only", "hits": report})
    print(report)
''')

md(r'''
## 12. Chuẩn bị benchmark một lần, khóa subsets cho tất cả runs

| Dataset | Validation | Test | Metric |
|---|---:|---:|---|
| MMLU | 300 | 2000 | Macro accuracy / subject |
| MMLU-Pro | 70 | 2000 | Macro accuracy / category |
| ARC-Challenge | 299 | 1172 | Accuracy |
| ARC-Easy | 570 | 2376 | Accuracy |
| OpenBookQA | 500 | 500 | Accuracy |
| SWAG | 300 | 2000 | Accuracy |
| CommonsenseQA | 300 | 900 | Accuracy |

Tổng mỗi vòng validation **2.339 câu**, test **10.948 câu**. Mean 7 metrics cho mỗi benchmark trọng số 1/7.
SWAG và CommonsenseQA lấy hai phần **không giao nhau từ validation có nhãn**; test gốc không có nhãn public phù hợp.
Theo code evaluator, SWAG có 4 options, CommonsenseQA có 5; Table 6 in đảo 5/4 ở hai dòng này.
MMLU-Pro có tới 10; ARC chọn theo labels/options thực của từng hàng.
Nhánh `paper` giới hạn eval input 1024 và lấy số options thực của từng hàng; đây là quyết định tái dựng.
Code evaluator public không truncate và dùng số options cố định mỗi benchmark, được giữ ở nhánh `official`.

Manifest ghi nguyên indices và SHA256. Không resample theo training seed.
Các subsets này **không được khẳng định trùng tác giả**; Table 7 chỉ nêu counts.
''')
code('''
from hmora.benchmarks import prepare_benchmarks, SPECS
from hmora.colab_data import verify_benchmarks
import hashlib
bench_key = hashlib.sha256(json.dumps({"seed": CONFIG["benchmark_seed"],
    "revisions": CONFIG["data"]["benchmark_revisions"]}, sort_keys=True).encode()).hexdigest()[:16]
BENCH_DIR = WORK / "data" / f"benchmarks-{bench_key}"
BENCH_BACKUP = PERSIST / "datasets" / f"benchmarks-{bench_key}"
if (BENCH_BACKUP / "benchmark_manifest.json").exists() and not (BENCH_DIR / "benchmark_manifest.json").exists():
    shutil.copytree(BENCH_BACKUP, BENCH_DIR, dirs_exist_ok=True)
if not (BENCH_DIR / "benchmark_manifest.json").exists():
    prepare_benchmarks(BENCH_DIR, CONFIG["data"]["benchmark_revisions"], CONFIG["benchmark_seed"])
benchmark_manifest = verify_benchmarks(BENCH_DIR)
assert all(r["revision"] == CONFIG["data"]["benchmark_revisions"][key.split("/")[1]]
           for key, r in benchmark_manifest["subsets"].items())
shutil.copytree(BENCH_DIR, BENCH_BACKUP, dirs_exist_ok=True)
print({k: v["count"] for k, v in benchmark_manifest["subsets"].items()})
''')

md(r'''
## 13. Bốn thiết kế lightweight: thay đổi đúng phần nào?

1. **Single LoRA:** `o_proj`, `down_proj` dùng một LoRA rank 8, bỏ MoRA/router tại hai projection này.
2. **Router Sharing:** Q/K/V dùng chung **một router mỗi decoder layer**; up/gate dùng chung một router khác.
   Không dùng chung router giữa mọi decoder layers; không đồng nhất weights của experts.
3. **Hydra LoRA:** một A chung giữa 8 experts của cùng projection; mỗi expert có B riêng.
4. **LoRA+:** LR(B)=ηB×LR(A), áp dụng cả B của single LoRA; với “All”, ηB=2 nên B dùng 4e-5 sau warmup.

Appendix C viết 3 tiểu mục, gộp hai ý cuối thành **Hydra LoRA+**. Vì vậy có 4 ý thiết kế,
nhưng không có bốn cấu trúc MoE hoàn toàn độc lập. Table 10 thử Hydra riêng và Hydra+ theo 5 ηB;
`loraplus_only_extra` là tùy chọn học thêm, **không có reference paper riêng**.

HMoRA gốc phải tắt cả bốn; “All” bật cả bốn. Cột TP chia trainables cho số parameter **backbone gốc**,
không chia tổng backbone+adapter. Ước lượng đã kiểm tra: Base 97.421.336 (~6.3108%), All 60.344.912 (~3.9091%).
Table 2 ghi All 3.90%; chênh .0091 điểm phần trăm là sai khác nhỏ ở TP, không được ép code sửa parameter count để khớp.
''')

code('''
import copy
import importlib
from dataclasses import asdict
import hmora.telemetry as tracking_module
# Nếu vừa sửa/chạy lại cell 8.4, lấy config mới thay vì bản import đã cache.
tracking_module = importlib.reload(tracking_module)
TRACKING_CONFIG = tracking_module.TRACKING_CONFIG

def make_run_config(method, seed):
    adapter = copy.deepcopy(CONFIG["adapter"])
    adapter.update(copy.deepcopy(CONFIG["variants"][method]))
    cfg = {
        "method": method, "seed": seed, "model": copy.deepcopy(CONFIG["model"]),
        "precision": CONFIG["precision"], "full_ft": method == "full_ft",
        "output": str(RUN_ROOT / method / f"seed{seed}"),
        "adapter": asdict(AdapterConfig(**adapter)),
        "data": {"train": str(FLAN_MANIFEST), "benchmarks": str(BENCH_DIR),
                 **{k: CONFIG["data"][k] for k in ["max_source_length", "max_target_length", "train_prompt", "eval_prompt"]}},
        "training": copy.deepcopy(CONFIG["training"]), "wandb": copy.deepcopy(CONFIG["wandb"]),
        "tracking": copy.deepcopy(TRACKING_CONFIG),
    }
    cfg["wandb"].update(name=f"{method}-seed{seed}", group=CONFIG["experiment_id"])
    return cfg

RUN_PLAN = [(method, seed) for seed in CONFIG["seeds"] for method in CONFIG["methods"]]
for method, seed in RUN_PLAN:
    cfg = make_run_config(method, seed)
    print(method, seed, "eta_B=", cfg["adapter"]["eta_b"], "output=", cfg["output"])
''')

md('''
### 13.1 Kiểm tra parameter counts trên meta device, không tải weights 1.5B

Cell này chỉ tải config/tokenizer nhỏ. Thấy đúng TP chứng minh bố trí tham số hợp lý,
không chứng minh forward, data hay accuracy đã giống tác giả.
''')
code('''
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from hmora.model import HMoRA
from hmora.train import parameter_groups
base_config = AutoConfig.from_pretrained(**{"pretrained_model_name_or_path": CONFIG["model"]["name"],
                                           "revision": CONFIG["model"]["revision"]})
tokenizer_check = AutoTokenizer.from_pretrained(CONFIG["model"]["name"], revision=CONFIG["model"]["revision"])
question_ids = tokenizer_check.encode("?", add_special_tokens=False)
assert len(question_ids) == 1
assert all(len(tokenizer_check.encode(c, add_special_tokens=False)) == 1 for c in "ABCDEFGHIJ")
parameter_report = {}
for method in dict.fromkeys(CONFIG["methods"] + ["hmora_base", "hmora_light"]):
    cfg = make_run_config(method, CONFIG["seeds"][0])
    with torch.device("meta"):
        base = AutoModelForCausalLM.from_config(base_config, attn_implementation="eager")
        wrapped = HMoRA(base, AdapterConfig(**cfg["adapter"]), question_ids[0], cfg["full_ft"])
    parameter_report[method] = wrapped.counts()
    groups = parameter_groups(wrapped, CONFIG["training"]["lr"], CONFIG["training"]["weight_decay"])
    assigned = [p for group in groups for p in group["params"]]
    assert len(assigned) == len({id(p) for p in assigned})
    print(method, parameter_report[method], "LR groups:", sorted({g["lr"] for g in groups}))
    del wrapped, base, assigned, groups
write_json(RUN_ROOT / "parameter_counts.json", parameter_report)
''')

md(r'''
## 14. Huấn luyện và tự resume run chưa xong

Cell tiếp theo **bắt đầu train thật**, không dùng dữ liệu mẫu. Lần chạy đầu tải pretrained weights.
Mặc định xử lý **hai runs cùng seed 42 trong một lần gọi**: HMoRA gốc rồi lightweight;
tự bỏ qua run đã có `result.json`, tự resume checkpoint hoàn chỉnh gần nhất.
Nếu Colab ngắt trước khi xong, chạy lại sau khi dựng lại môi trường và data paths.

**Colab Pro+ chạy nền:** sau khi cấp quyền Drive, đăng nhập W&B và thấy chính cell train này đang chạy,
có thể đóng trình duyệt/tắt máy cá nhân để VM tiếp tục. Hai runs nằm trong cùng cell, tự chuyển lần lượt;
Background execution của Pro+ được bật sẵn khi còn CU theo [Google Colab](https://github.com/googlecolab/colabtools/issues/4874).
[FAQ](https://research.google.com/colaboratory/faq.html) nêu giới hạn tới 24 giờ cho phiên chạy liên tục,
không phải thời lượng vô hạn hay 24 giờ mới từ lúc đóng tab. Dừng/restart/xóa runtime sẽ ngắt train.
Theo dõi qua W&B; nếu mở lại thấy cell còn chạy thì chỉ kết nối lại, không khởi chạy thêm lần nữa.

W&B lưu LM/token/task loss, tổng loss, grad norm, LR min/max, examples, thời gian optimizer step,
peak allocated VRAM, 7 validation accuracies và validation mean. Trục `global_step` đếm optimizer updates.
Test metrics chỉ đưa lên summary khi train kết thúc. `wandb.watch` không bật để tránh overhead.
Routing, expert responses, gradient LM–aux và các probe được thu **ngay trong lượt train này** theo TRACKING_CONFIG.
W&B có thêm `tracking/routing_mean/*`, `tracking/gradient/*`, `tracking/probe/*`, `tracking/ablation/*` và
`validation/<benchmark>/option_nll`, `brier`, `ece`. Dữ liệu chi tiết ở `tracking/` trên Drive.

Checkpoint lưu mỗi `save_every` steps và khi validation tốt hơn; có weights, optimizer, scheduler,
RNG, sampler cursor và trạng thái probe tracking. Giữ hai checkpoint gần nhất + best. Mất runtime có thể mất tối đa phần từ checkpoint gần nhất.
Các thư mục `.incomplete` không dùng để resume; không tự lấy checkpoint thiếu file.

**Ngân sách:** 2 phương pháp×1 seed là tối đa **20k optimizer steps và 100 vòng validation**;
mỗi vòng 2.339 câu. Early stopping có thể giảm. Đo tốc độ vài chục bước trên GPU thực để ước tính chi phí.
Full FT và baseline không bật trong kế hoạch mặc định.
''')
code('''
from hmora.colab_runtime import train_colab
completed_this_session = 0
for method, seed in RUN_PLAN:
    cfg = make_run_config(method, seed)
    if (Path(cfg["output"]) / "result.json").exists():
        continue
    print(f"START {method} seed={seed}", flush=True)
    result = train_colab(cfg, resume=CONFIG["resume"])
    print("DONE", method, seed, "test mean=", result["test"]["average_accuracy"], flush=True)
    completed_this_session += 1
    if completed_this_session >= CONFIG["max_runs_per_session"]:
        break
print("Runs hoàn thành trong lần gọi này:", completed_this_session)
''')

md(r'''
## 15. Kết quả seed 42 và đối chiếu tham khảo Table 2 / Table 10

Các số **paper** dưới đây được chép riêng làm reference, không phải kết quả notebook.
Từ `result.json` thật, lấy trực tiếp score **của seed 42**, không tính mean/std qua seeds.
Delta theo **điểm phần trăm** (notebook accuracy 0..1, paper 0..100).
Trạng thái `single_seed_complete` nghĩa là đã xong kế hoạch một seed của phương pháp đó;
`NOT_RUN` nghĩa là chưa có kết quả. Cột paper vẫn là trung bình 5 lần do tác giả báo,
vì vậy delta chỉ là đối chiếu tham khảo, không chứng minh khớp trung bình paper.
Trung bình **7 benchmark trong cùng run** và macro accuracy theo subject vẫn giữ đúng protocol;
đây là các metric khác với trung bình giữa nhiều training seeds.
Paper không cung cấp đầy đủ std/indices nên không có threshold thống kê để tự tuyên bố “khớp”.

Các baseline tùy chọn tái dựng theo E.2. Paper nói đã tune baseline và báo best nhưng không công bố toàn bộ
search space/best configs. Chạy những baseline này chỉ tạo comparison kiểm soát chung;
không được coi đó là tái lập toàn bộ best baseline của tác giả.
''')
code('''
import pandas as pd
import numpy as np
PAPER_COLUMNS = ["mmlu", "mmlu_pro", "arc_c", "arc_e", "openbookqa", "swag", "commonsenseqa", "average_accuracy"]
PAPER_REFERENCE = {
    "full_ft": [54.12,25.09,69.13,85.10,82.35,55.11,71.16,63.15],
    "lora_r8": [52.89,23.77,67.52,83.92,79.96,50.51,66.72,60.76],
    "lora_r64": [53.34,24.24,68.60,84.90,80.93,53.33,70.64,62.28],
    "molora": [53.95,25.26,69.10,85.44,81.98,54.43,70.98,63.02],
    "mixlora": [53.95,24.81,68.94,85.09,81.15,52.44,70.31,62.38],
    "hydralora": [54.10,25.08,69.32,85.11,81.29,53.66,70.33,62.70],
    "hmora_base": [54.63,26.59,71.47,85.87,83.23,55.28,72.08,64.16],
    "hmora_light": [54.02,25.61,70.73,85.63,82.20,56.40,72.59,63.88],
    "router_sharing_only": [54.52,25.68,71.27,85.41,82.83,56.58,72.08,64.05],
    "single_lora_only": [53.41,25.23,69.81,85.18,81.35,56.13,70.88,63.14],
    "hydra_only": [53.75,26.27,70.01,85.41,81.55,55.64,71.11,63.39],
    "hydra_plus_1.2": [53.78,25.39,69.35,85.41,82.82,54.30,71.36,63.20],
    "hydra_plus_1.4": [53.53,25.27,69.15,85.38,81.68,54.85,71.16,63.00],
    "hydra_plus_1.6": [53.17,25.08,69.47,85.58,81.35,54.55,71.93,63.02],
    "hydra_plus_1.8": [53.79,24.99,68.89,85.52,83.50,54.78,71.65,63.30],
    "hydra_plus_2.0": [53.40,26.81,70.89,85.35,82.76,55.68,71.97,63.84],
}
records, comparison = [], []
for method in CONFIG["methods"]:
    results = []
    for seed in CONFIG["seeds"]:
        path = RUN_ROOT / method / f"seed{seed}" / "result.json"
        if path.exists():
            item = json.loads(path.read_text())
            row = {"method": method, "seed": seed, "best_step": item["best_step"],
                   "TP_percent": item["parameters"]["trainable_percent_of_base"]}
            row.update({name: 100 * item["test"][name]["selection_accuracy"] for name in PAPER_COLUMNS[:-1]})
            row["average_accuracy"] = 100 * item["test"]["average_accuracy"]
            records.append(row)
            results.append(row)
    for column in PAPER_COLUMNS:
        values = np.array([r[column] for r in results], dtype=float)
        paper = PAPER_REFERENCE.get(method, [float("nan")] * 8)[PAPER_COLUMNS.index(column)]
        score = float(values[0]) if len(values) == 1 else float("nan")
        comparison.append({"method": method, "metric": column, "seed": CONFIG["seeds"][0], "runs": len(values),
            "status": "single_seed_complete" if len(values) == 1 else "NOT_RUN",
            "paper_five_seed_mean_percent": paper, "observed_percent": score,
            "delta_pp": score - paper})
per_seed = pd.DataFrame(records, columns=["method", "seed", "best_step", "TP_percent", *PAPER_COLUMNS])
comparison = pd.DataFrame(comparison)
per_seed.to_csv(RUN_ROOT / "per_seed_results.csv", index=False)
comparison.to_csv(RUN_ROOT / "paper_comparison.csv", index=False)
display(comparison)
''')

md('''
### 15.1 Vẽ đường học và kiểm tra chi phí thực tế

Từ history thật, vẽ LM loss và validation; ước lượng thời gian train thuần.
Không so trực tiếp giây/bước của Colab với A40 Figure 2(c): kernel, dtype, dispatch và hardware khác nhau.
Chỉ so tương đối các biến thể trên cùng GPU/protocol. Tổng thời gian còn gồm validation, tải, ghi checkpoint.
''')
code('''
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
has_history = False
for method in CONFIG["methods"]:
    history_file = RUN_ROOT / method / f"seed{CONFIG['seeds'][0]}" / "history.jsonl"
    if not history_file.exists():
        continue
    frame = pd.read_json(history_file, lines=True).drop_duplicates("global_step", keep="last")
    has_history = True
    axes[0].plot(frame["global_step"], frame["train/lm_loss"], label=method, alpha=.8)
    if "validation/average_accuracy" in frame:
        val = frame.dropna(subset=["validation/average_accuracy"])
        axes[1].plot(val["global_step"], val["validation/average_accuracy"] * 100, label=method, marker=".")
    median = frame["time/train_step_seconds"].iloc[min(20, max(0, len(frame)-1)):].median()
    print(method, "median train sec/update=", median, "10k train-only hours≈", median * 10000 / 3600)
axes[0].set(xlabel="Optimizer step", ylabel="LM loss")
axes[1].set(xlabel="Optimizer step", ylabel="Validation mean (%)")
if has_history:
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
fig.tight_layout()
fig.savefig(RUN_ROOT / "learning_curves.png", dpi=160)
plt.show()

# Vẽ lại từ log đã thu trong cùng lượt fine-tuning: chỉ đọc CPU, không train hoặc load model.
tracking_plots = [
    ("tracking/routing_mean/gate_all/mean_entropy", "Gate entropy (nats)"),
    ("tracking/probe/train_nll", "Fixed TRAIN probe NLL"),
    ("tracking/gradient/token_router/cosine", "Token-router LM/aux gradient cosine"),
    ("tracking/gradient/B/aux_lm_ratio", "B weighted-aux / LM gradient norm"),
]
fig_tracking, axes_tracking = plt.subplots(2, 2, figsize=(12, 8))
for ax, (metric, ylabel) in zip(axes_tracking.flat, tracking_plots):
    drawn = False
    for method in CONFIG["methods"]:
        path = RUN_ROOT / method / f"seed{CONFIG['seeds'][0]}" / "history.jsonl"
        if path.exists():
            frame = pd.read_json(path, lines=True).drop_duplicates("global_step", keep="last")
            if metric in frame:
                rows = frame.dropna(subset=[metric])
                ax.plot(rows["global_step"], rows[metric], label=method, marker=".")
                drawn = True
    ax.set(xlabel="Optimizer step", ylabel=ylabel)
    ax.grid(alpha=.2)
    if drawn:
        ax.legend()
fig_tracking.tight_layout()
fig_tracking.savefig(RUN_ROOT / "tracking_curves.png", dpi=160)
plt.show()
''')

md(r'''
## 16. Cách mở rộng baseline và ablation mà không đổi thí nghiệm chính

Đổi `methods` trong CONFIG sang danh sách cần chạy; giữ revisions/sampling/benchmark seeds cố định.
Ví dụ Table 10: `hmora_base`, `router_sharing_only`, `single_lora_only`, `hydra_only`,
`hydra_plus_1.2`, `hydra_plus_1.4`, `hydra_plus_1.6`, `hydra_plus_1.8`, `hydra_plus_2.0`, `hmora_light`.
Table 2 thêm `full_ft`, `lora_r8`, `lora_r64`, `molora`, `mixlora`, `hydralora`.
Không gọi full fine-tuning là một lightweight design. Full FT có memory/checkpoint rất lớn;
runner dùng FP32 master weights/AdamW và BF16 autocast, không optimizer 8-bit hay sharding.

Nếu muốn kiểm tra các sweep paper: γc∈{0,.2,.4,.6,.8}; ε/μ theo Table 9;
không tự tìm config đạt gần paper nhất dựa trên test. Chốt hyperparameters bằng validation rồi đánh giá test.
Mỗi thay đổi config của một method cần `experiment_id` mới; không resume optimizer cũ sang thí nghiệm khác.
''')

md(r'''
## 17. Đọc checkpoint tốt nhất và phân tích router

Checkpoint HMoRA của notebook dùng layout riêng, không nạp trực tiếp bằng `HMoRaModel.from_pretrained` của tác giả.
Khôi phục backbone đúng revision, tokenizer đã lưu, rồi trainable tensors của wrapper.
Cell dưới chỉ khai báo hàm; gọi sau khi đã có best checkpoint. Không cần API sinh văn bản trả phí.
Để tái lập Figure 4/E.8 đầy đủ cần probe 100 câu×57 subjects, router/module được chọn cố định,
và các run CGJS/no auxiliary/balancing riêng; không thể suy ra toàn bộ E.8 từ Table 2.
''')
code('''
from hmora.colab_runtime import resolve_checkpoint
from hmora.checkpoint import checkpoint_metadata, restore_weights
from hmora.train import build_model, precision_context
from hmora.data import encode_source

def inspect_best_router(method, seed, sources):
    import gc
    path = resolve_checkpoint(RUN_ROOT / method / f"seed{seed}", "best", verify=True)
    cfg = checkpoint_metadata(path)["run_config"]
    model, tok, device = build_model(cfg, str(path / "tokenizer"))
    restore_weights(model, path)
    model.eval()
    task = encode_source(tok, sources, cfg["data"]["max_source_length"]).to(device)
    try:
        with torch.no_grad(), precision_context(device, cfg["precision"]):
            model.set_tasks(task.input_ids, task.attention_mask)
            result = {name: router.statistics() for name, router in model.routers.items() if router.task_p is not None}
        return result
    finally:
        model.clear()
        del model, task
        gc.collect()
        torch.cuda.empty_cache()
# Ví dụ sau khi train, bỏ dấu #:
# report = inspect_best_router("hmora_light", 42, ["Translate to French: The weather is nice."])
# display(report)
''')

md(r'''
## 18. Checklist báo cáo trung thực và nguồn đọc thêm

- Có đủ 10M sample indices, đúng bốn quotas, dataset/model SHA và benchmark manifests.
- Có một completed seed 42 cho mỗi phương pháp trong kế hoạch; test chỉ sau validation selection.
- Báo cáo 7 metrics của seed 42, delta pp tham khảo với mean paper, parameter counts, early-stop step, precision, actual batch/accum và GPU.
- Không tính std hoặc gọi kết quả một seed là trung bình 5 seeds của paper; ghi rõ giới hạn biến thiên ngẫu nhiên chưa được đo.
- Nêu rõ sampling/split indices tái dựng và quyết định còn thiếu trong paper; không tuyên bố trùng data tác giả.
- Nếu khác số: kiểm tra data → prompt/tokenization → metric → model counts → LR groups → module semantics.
  Không sửa test/prompt sau khi xem test để ép gần số reference.
- Muốn exact reproduction, cần tác giả cung cấp original manifests, final configs, 5 seeds,
  model/tokenizer revision, checkpoints và validation logs.

Nguồn:
[paper/OpenReview](https://openreview.net/forum?id=lTkHiXeuDl),
[code chính thức đã khóa](https://github.com/LiaoMengqi/HMoRA/tree/71b45b63f58a7ca30d1ec834174eeca16587a694),
[FLAN public](https://huggingface.co/datasets/sordonia/flan-10k-flat),
[Qwen2 base](https://huggingface.co/Qwen/Qwen2-1.5B),
[Colab resource limits](https://research.google.com/colaboratory/faq.html#resource-limits),
[W&B SDK đã khóa](https://github.com/wandb/wandb/tree/v0.27.0).

**Kết quả Colab ngày 10/11/2026:** đã hoàn tất HMoRA và lightweight trên Qwen2-1.5B với seed 42,
mean test lần lượt **59,179%** và **60,056%** trên 7 benchmark. Best checkpoint ở step 400/600;
hai run dừng sớm ở step 2400/2600. Đây là kết quả một seed, chưa đạt accuracy Table 2.
Số liệu có nguồn artifacts và SHA256 tại `results/qwen2_paper_v1.seed42.json` trong repository.
''')

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3.12'},
    'colab': {'name': '01_HMoRA_Paper_Reproduction_Colab.ipynb', 'provenance': [], 'toc_visible': True},
    'accelerator': 'GPU',
})
nbf.validate(notebook)
target = ROOT / '01_HMoRA_Paper_Reproduction_Colab.ipynb'
nbf.write(notebook, target)
sources = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files}
(ROOT / 'docs' / 'NOTEBOOK_SOURCE_HASHES.json').write_text(json.dumps(sources, indent=2) + '\n', encoding='utf-8')
print(f'Wrote {target.name}: {len(cells)} cells; {target.stat().st_size:,} bytes')
