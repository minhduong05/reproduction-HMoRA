"""Notebook 02: actual author implementation, one original-HMoRA seed."""
import copy
import json
from pathlib import Path
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
old = nbf.read(ROOT / '01_HMoRA_Paper_Reproduction_Colab.ipynb', as_version=4)
old_code = [c.source for c in old.cells if c.cell_type == 'code']
ns = {}
exec(next(s for s in old_code if s.startswith('CONFIG =')), ns)
cfg = copy.deepcopy(ns['CONFIG'])
cfg.update(experiment_id='qwen2_author_base_seed42_v3', work_dir='/content/hmora_author_base',
    methods=['hmora_base_author'], seeds=[42], max_runs_per_session=1,
    numeric_mode='author_fp32', precision='fp32', ce_mode='native_full', memory_preflight=True,
    baseline_validation=True, min_gpu_gib=75, allow_tf32=False, attention_implementation='auto',
    upstream={'url': cfg['upstream']['url'], 'commit': cfg['upstream']['commit'],
              'path': '/content/hmora_author_source_71b45b63'},
    variants={'hmora_base_author': {}})
cfg['figures'] = {'layers': [0, 12, 27], 'show': True}
cfg['adapter'].update(semantics='official', scaling='rslora', hydra=False, share_qkv=False,
                       share_up_gate=False, single_modules=[], eta_b=1.)
cfg['training'].update(implementation='author_code_with_paper_schedule', max_grad_norm=None)
cfg['data'].update(train_pair_max_length=1024, task_max_length=1024, task_aux_max_length=1000)
cfg['wandb'].update(project='hmora-author-base-reproduction')
cfg['packages'].update(peft='0.13.2', accelerate='0.34.2', psutil='6.1.1')
cfg.pop('run_upstream_parity', None)
cells = []
def md(s):
    cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(s).strip()))
def code(s):
    cells.append(nbf.v4.new_code_cell(textwrap.dedent(s).strip()))
def find(marker):
    matches = [s for s in old_code if marker in s]
    assert len(matches) == 1, (marker, len(matches))
    return matches[0]

md('''
# 02 — HMoRA gốc bằng code tác giả, một seed, tracking trong cùng lượt train

**Build 2026-11-15-author-native-final-v3. Chỉ chạy HMoRA w/o lightweight, seed 42.**
Notebook này dùng trực tiếp các lớp từ repo [LiaoMengqi/HMoRA](https://github.com/LiaoMengqi/HMoRA)
tại commit `71b45b63f58a7ca30d1ec834174eeca16587a694`, có SHA256 kiểm tra trước import.
Không resume checkpoint notebook 01; kết quả nằm trong experiment mới.

Model **Qwen/Qwen2-1.5B base**, không phải Qwen2.5 hoặc Instruct.
Mục tiêu: kiểm tra xem thay các quyết định triển khai của notebook 01 bằng hành vi code tác giả
có thu hẹp khoảng cách Table 2 không. Chưa có bằng chứng trước run rằng accuracy sẽ đạt paper.

Đọc `HUONG_DAN_02_HMoRA_AUTHOR_COLAB.md` trước khi dùng GPU.
Bạn chỉ upload notebook này; các cell tạo đủ support code, test và clone upstream đã khóa.
V2 bổ sung đối chiếu nhiều optimizer updates với chính hàm train() không sửa của tác giả;
prompt/target, scheduler và clipping gọi hàm gốc. Dùng experiment_id v2 để không trộn code với v1.
''')
md('''
## 1. Run này giống tác giả ở đâu, còn khác ở đâu?

| Thành phần | Notebook 02 |
|---|---|
| Model/router/expert/task encoder | **Lớp thật từ repo tác giả**, không dùng bản viết lại để train |
| LoRA scaling | alpha/sqrt(rank), alpha=8, rank=8 → khoảng 2,828 |
| Alpha hybrid | Học được như code tác giả |
| CGJS | Gọi trực tiếp divergence_loss của tác giả, clamp từng mẫu |
| Tokenizer/padding/positions | Left padding, task encoder dùng đuôi bảng vị trí như upstream |
| Tokenize train | Cặp source/target, tổng 1024; task source riêng 1024; task auxiliary 1000 |
| Hàm example_train.py | Gọi trực tiếp format_source/format_target/create_scheduler/clip_gradients đã khóa hash |
| Backward | LM/token loss **không chia accumulation**, task auxiliary backward như upstream |
| Optimizer | AdamW WD cho mọi trainable, gồm 2 groups như tác giả; mặc định không clip |
| Thứ tự mẫu train | DataLoader shuffle native dùng RNG chung; khác thứ tự sampler riêng của notebook 01 |
| Đánh giá | Chạy hàm evaluate thật của tác giả, không cắt input; lấy thêm calibration từ cùng logits |
| HMoRA gốc | Không Hydra, không chia router, không single LoRA; eta_B=1 |
| Hyperparameters thí nghiệm | LR2e-5, eps4/mu−2/gamma1/.4/lambda.003 theo paper; không sao chép flags lightweight README |
| Precision mặc định | **FP32 như example_train.py**; BF16 toàn model là tùy chọn ghi rõ như nhánh train.py |
| Lịch selection | Tối đa 10k optimizer steps, eval/200, patience10, best mean7 theo paper |
| FLAN/split | Cùng bank/indices notebook 01; thứ tự train native khác, không biết original indices tác giả |

Public example không có validation/early stopping; notebook thêm phần này để đối chiếu Table 2.
Giới hạn step dùng đúng cap 10.000 theo paper; script public có điều kiện `step > max_steps`
nên có thể chạy 10.001. Mọi khác biệt được ghi trong config/environment.
Môi trường Torch2.5.1/Transformers4.44.2 để chạy Colab, không phải nguyên môi trường cũ tác giả.
Không gọi đây là toàn bộ thí nghiệm Table2 giống hệt: sampled indices, subsets và launch config gốc
chưa được cung cấp. Script public không có validation/early stopping/Colab resume/W&B.
README Quick Start bật lightweight; chép nguyên lệnh đó sẽ không còn là HMoRA gốc bạn yêu cầu.
''')
md('''
## 2. Một cell CONFIG cho toàn bộ run

**Colab: Runtime → Change runtime type → Runtime Version `2026.07`, A100 80GB.**
Runtime Latest dùng Python3.13, không tương thích stack đã khóa.

Mặc định `numeric_mode="author_fp32"` giữ nhánh số học example_train.py gần nhất.
`author_bf16` chuyển **cả model và trainables sang BF16** như train.py của tác giả,
không phải BF16 compute + FP32 master của notebook 01. Đây là thay đổi thực nghiệm,
phải đổi experiment_id trước run đầu và giữ nguyên khi resume.
Không bật QLoRA/8-bit, không tự giảm batch hoặc giới hạn source khi gặp OOM.
''')
code('CONFIG = ' + repr(cfg) + '''

# Có thể sửa các giá trị trong dict phía trên trước run đầu.
assert CONFIG['numeric_mode'] in {'author_fp32', 'author_bf16'}
CONFIG['precision'] = 'fp32' if CONFIG['numeric_mode'] == 'author_fp32' else 'bf16'
assert CONFIG['methods'] == ['hmora_base_author'] and CONFIG['seeds'] == [42]
assert not any(CONFIG['adapter'][k] for k in ['hydra', 'share_qkv', 'share_up_gate', 'single_modules'])
''')
# Pretty Python without JSON true/null and without a single huge line.
import pprint
cells[-1].source = cells[-1].source.replace('CONFIG = ' + repr(cfg), 'CONFIG = ' + pprint.pformat(cfg, sort_dicts=False, width=100))
md('''
### 2.1 Điều cần giữ cố định

Dataset seed42 tạo index 10M; training seed42 khởi tạo/dropout/shuffle; benchmark seed42 dựng subsets.
Nguồn FLAN là bản 10,9M hàng được paper dẫn, không phải toàn bộ raw FLAN v2.
Sampling có hoàn lại, đúng bốn quotas; không gọi 10M là số mẫu unique.
Notebook tái dùng index/benchmark backup trong `MyDrive/HMoRA_reproduction/datasets` nếu có.
Bank 10M giữ nguyên nhưng thứ tự DataLoader native khác notebook 01, nên các mẫu đã thấy
trước early stopping có thể khác. So sánh 01–02 không phải phép thử chỉ đổi duy nhất implementation.
Không tự bổ sung OpenBookQA train/facts hoặc đổi prompt sau khi đã nhìn test.
''')
md('''
## 3. Cài môi trường

Lần đầu tải Torch CUDA có thể lâu. Nếu báo **cài xong, cần Restart session**, đây là bước chủ động:
Runtime → Restart session, rồi chạy lại từ CONFIG. Không xóa runtime để restart Python.
Sau khi kiểm tra đủ phiên bản, cell hiện Working directory. FP32 phải chờ memory preflight bên dưới.
''')
installer = find('import importlib.metadata as metadata')
installer = installer.replace('print("Notebook build: 2026-11-09-expert-memory-v2")',
                              'print("Notebook build: 2026-11-15-author-native-final-v3")')
installer = installer.replace('WORK.mkdir(parents=True, exist_ok=True)', '''
cached_hmora = sys.modules.get('hmora')
if cached_hmora is not None and Path(cached_hmora.__file__).resolve().parent != (WORK / 'hmora').resolve():
    raise RuntimeError('Đang giữ package hmora của notebook khác. Restart session rồi chạy lại CONFIG.')
WORK.mkdir(parents=True, exist_ok=True)''')
code(installer)
md('''
## 4. Support code, checkpoint và tracking

Các file model của notebook 01 dưới đây chỉ là dependencies/utility của test và telemetry.
**Training ở notebook này gọi `build_author_model`, không gọi `hmora.model.HMoRA`.**
Sau clone sẽ in module và đường dẫn lớp thật để kiểm tra.
Các cell writefile phải chạy sau mỗi runtime mới. Không sửa file upstream hoặc bỏ kiểm tra hash.
''')
common = []
for s in old_code:
    if s.startswith('%%writefile hmora/'):
        name = s.split('\n', 1)[0].removeprefix('%%writefile ')
        common.append(name)
        code('%%writefile ' + name + '\n' + (ROOT / name).read_text(encoding='utf-8'))
for name in ['hmora/upstream_bridge.py', 'hmora/upstream_training.py', 'hmora/upstream_runtime.py', 'hmora/upstream_evaluate.py', 'hmora/upstream_telemetry.py', 'hmora/upstream_figures.py', 'docs/UPSTREAM_COLAB_LOCK.json']:
    if name.endswith('upstream_telemetry.py'):
        md('''
### 4.1 TRACKING — mọi phép đo trong cùng run

`TRACKING_CONFIG` ở đầu cell kế tiếp: routing/entropy/utilization, task decisions, gradient LM–aux,
expert cosine/CKA/cancellation, effective rank, fixed train probes, MI/task association,
task-input sensitivity và ablation drop-second/uniform/token-only/task-only.
Calibration ECE/Brier/NLL dùng lại logits validation/test, không thêm forward.
Alpha học được cũng được đo gradient. Expert norms là clean BA, chưa nhân scaling; cosine/CKA là diagnostic.
Probe/ablation không optimizer.step, giữ RNG/modes, không dùng test để chọn cấu hình.
Full exposure log ở `train_examples.jsonl` ghi mọi mẫu đã tiêu thụ, khác task_decisions lấy mẫu định kỳ.
''')
    code('%%writefile ' + name + '\n' + (ROOT / name).read_text(encoding='utf-8'))
md('''
## 5. Clone code tác giả đúng commit, kiểm tra nguồn thật

Không `pip install` repo tác giả đè package support. Import namespace riêng tránh nhầm code.
Nếu thư mục đã tồn tại nhưng sai commit/hash, cell dừng để kiểm tra, không tự reset/xóa.
''')
code('''
import subprocess, os
from pathlib import Path
AUTHOR_DIR = Path(CONFIG['upstream']['path'])
if not AUTHOR_DIR.exists():
    subprocess.run(['git', 'clone', '--no-checkout', CONFIG['upstream']['url'], str(AUTHOR_DIR)], check=True)
    subprocess.run(['git', '-C', str(AUTHOR_DIR), 'checkout', '--detach', CONFIG['upstream']['commit']], check=True)
head = subprocess.check_output(['git', '-C', str(AUTHOR_DIR), 'rev-parse', 'HEAD'], text=True).strip()
assert head == CONFIG['upstream']['commit'], 'Upstream checkout sai commit'
from hmora.upstream_bridge import load_author
AUTHOR = load_author(AUTHOR_DIR, WORK / 'docs/UPSTREAM_COLAB_LOCK.json')
print('ACTUAL_AUTHOR_PACKAGE:', AUTHOR.__file__)
print('ACTUAL_AUTHOR_ADAPTER:', AUTHOR.model.AdapterLinear.__module__)
from hmora.upstream_training import repository_readiness
AUTHOR_RELEASE = repository_readiness(AUTHOR_DIR, WORK / 'docs/UPSTREAM_COLAB_LOCK.json')
assert AUTHOR_RELEASE['commit'] == CONFIG['upstream']['commit']
print('BUNDLED_SAMPLE:', AUTHOR_RELEASE['sample'])
print('NOT_ARCHIVED_TABLE2:', AUTHOR_RELEASE['unavailable'])
''')
md('''
### 5.0 Repo có đủ code và data không?

Repo chứa code cốt lõi HMoRA, script train ví dụ, formatter/evaluator và generation demo.
File `dataset/example_data.parquet` chỉ có **7.192 dòng**, hai cột source/target, khoảng1,27MiB.
Nó đủ để thử pipeline; không thay thế **10 triệu lượt mẫu FLAN** của paper, không chứa full corpus.
Không dùng file sample đó cho run chính. Phần8 tải nguồn HF paper dẫn và dựng bank10M.
Quotas đúng không chứng minh cùng chỉ mục/task/template/split tác giả đã dùng.
Notebook ghi author_release_audit.json và các manifest để truy vết phần này.

Backbone là Qwen2-1.5B pretrained. Train HMoRA ở đây là fine-tune adapter/router/task encoder
trên backbone đã có, không khởi tạo ngẫu nhiên và pretrain toàn bộ1.5B weights.
''')
md('''
### 5.1 Đọc toàn bộ code model của tác giả ngay trong notebook

Cell này chỉ hiển thị file đã khóa; không chỉnh sửa hay tạo một bản thay thế.
Chú ý `TokenRouter`, `TaskRouter`, `MoRa`, `TaskEncoder`, `RouterManager`, `_apply_hmora`.
''')
code('''
from IPython.display import display, Code
display(Code(filename=str(AUTHOR_DIR / 'hmora/model.py'), language='python'))
''')
md('''
## 6. Kiểm thử CPU trước khi dùng model 1.5B

Test gọi lớp thật, có B khác 0 và alpha học được; so forward/gradient, nhiều optimizer updates,
scorer public, bật/tắt toàn bộ tracking, baseline RNG, memory preflight không đổi weights,
và interrupted/resumed run với uninterrupted. Có test **thực thi chính train() từ example_train.py**
với3optimizer updates, warmup và dropout; so chính xác từng trainable sau mỗi update.
Có test tokenizer cặp dài1024 và formatter của đủ7benchmarks so với source gốc.
Đây là10tests tiny CPU, chưa chứng minh accuracy/CUDA parity.
''')
for name in ['tests/test_pipeline.py', 'tests/test_colab.py', 'tests/test_upstream_colab.py']:
    code('%%writefile ' + name + '\n' + (ROOT / name).read_text(encoding='utf-8'))
code('''
test_env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'HMORA_UPSTREAM': str(AUTHOR_DIR)}
subprocess.run([sys.executable, '-m', 'pytest', 'tests/test_upstream_colab.py', '-q',
                '--junitxml=author-offline-tests.xml'], check=True, env=test_env)
''')
md('''
## 7. Kết nối Drive, HF, W&B và kiểm tra GPU

Secrets: `HF_TOKEN` (Read, thường tùy chọn cho public model) và `WANDB_API_KEY`; bật notebook access.
W&B dùng SDK0.27.0 để nhận key mới. Drive chứa kết quả, checkpoint và index data.
Run mới không ghi đè `qwen2_paper_v1` cũ. GPU run trước cần gần 70GiB; notebook này yêu cầu GPU ≥75GiB
và vẫn phải qua preflight FP32. Không cam kết mọi GPU/config đều vừa chỉ dựa parameter count.
''')
mount = find('import getpass, json, shutil')
mount = mount.replace('write_json(RUN_ROOT / "notebook_config.json", CONFIG)', '''
assert torch.cuda.get_device_properties(0).total_memory / 2**30 >= CONFIG['min_gpu_gib'], 'Cần A100 80GB cho run này'
torch.backends.cuda.matmul.allow_tf32 = CONFIG['allow_tf32']
write_json(RUN_ROOT / "notebook_config.json", CONFIG)''')
mount += '\nwrite_json(RUN_ROOT / "author_release_audit.json", AUTHOR_RELEASE)'
code(mount)
md('''
## 8. Khôi phục hoặc dựng chỉ mục FLAN 10M

Giữ nguyên bank/indices của run cũ; thứ tự tiêu thụ đổi sang DataLoader native dùng RNG chung.
Nếu backup có, index được khôi phục; cache Arrow cục bộ có thể vẫn phải tải lại sau runtime mất.
Quotas: 5.250.000 / 3.150.000 / 1.040.000 / 560.000.
Đây là reconstruction của sampled population, không biết indices của tác giả.
''')
code(find('from hmora.colab_data import prepare_index, IndexedFLAN'))
md('''
## 9. Chuẩn bị/khôi phục bảy benchmark

Giữ revision/seed/subset của run cũ để so thay implementation có kiểm soát.
OpenBookQA là đủ 500 validation và 500 test, không bốc subset test.
Test chỉ được chấm sau khi training/selection kết thúc; baseline chỉ đánh giá validation.
Preflight có đọc độ dài input test để kiểm tra shape, không chấm đáp án hay chọn hyperparameters.
Hàm evaluate thật của tác giả không truncation: MMLU-Pro dài hơn1024 được giữ đầy đủ.
''')
code(find('bench_key = hashlib.sha256'))
md('''
## 10. Khóa run config, chuẩn bị model thật và kiểm tra bộ nhớ

Đây là nơi tải weights. Preflight dùng shape tối đa, backward LM/token và task auxiliary,
dự trù hai Adam moments và gradient tích lũy, không optimizer.step và giữ RNG/modes.
Kiểm tra độ dài input benchmark, chạy synthetic eval ở shape lớn nhất theo evaluator không truncation.
Chỉ model vừa dựng được tái dùng để train.
Nếu OOM ở đây, dừng trước run dài; không tự đổi batch/precision hay bỏ guard.
Khi đổi numeric_mode/ce_mode, đổi experiment_id, restart session và dựng lại run từ đầu.
''')
code('''
import copy, importlib
from dataclasses import asdict
from hmora.config import AdapterConfig
import hmora.upstream_telemetry as tracking_module
tracking_module = importlib.reload(tracking_module)
TRACKING_CONFIG = tracking_module.TRACKING_CONFIG
RUN_CFG = {
    'method': 'hmora_base_author', 'seed': 42,
    'model': copy.deepcopy(CONFIG['model']), 'precision': CONFIG['precision'],
    'numeric_mode': CONFIG['numeric_mode'], 'ce_mode': CONFIG['ce_mode'], 'full_ft': False,
    'allow_tf32': CONFIG['allow_tf32'], 'attention_implementation': CONFIG['attention_implementation'],
    'memory_preflight': CONFIG['memory_preflight'], 'baseline_validation': CONFIG['baseline_validation'],
    'output': str(RUN_ROOT / 'hmora_base_author' / 'seed42'),
    'upstream': {**copy.deepcopy(CONFIG['upstream']), 'lock': str(WORK / 'docs/UPSTREAM_COLAB_LOCK.json')},
    'adapter': asdict(AdapterConfig(**CONFIG['adapter'])),
    'data': {'train': str(FLAN_MANIFEST), 'benchmarks': str(BENCH_DIR),
             **{k: CONFIG['data'][k] for k in ['max_source_length', 'max_target_length', 'train_prompt', 'eval_prompt',
                                             'train_pair_max_length', 'task_max_length', 'task_aux_max_length']}},
    'training': copy.deepcopy(CONFIG['training']), 'wandb': copy.deepcopy(CONFIG['wandb']),
    'tracking': copy.deepcopy(TRACKING_CONFIG),
}
RUN_CFG['wandb'].update(name='hmora-base-author-seed42', group=CONFIG['experiment_id'])
from hmora.upstream_runtime import prepare_author_run, train_author_colab
if (Path(RUN_CFG['output']) / 'result.json').exists():
    PREPARED = None
    print('Run đã hoàn tất; cell train sẽ đọc kết quả, không train lại.')
else:
    PREPARED = prepare_author_run(RUN_CFG)
    MODEL = PREPARED['model']
    print('PARAMETERS', MODEL.counts())
    print('NATIVE_CLASS', type(MODEL.author_model.model.layers[0].self_attn.q_proj))
    print('TRAINABLE_DTYPES', sorted({str(p.dtype) for p in MODEL.parameters() if p.requires_grad}))
    print('LEARNED_ALPHA_COUNT', sum(p.numel() for n,p in MODEL.named_parameters() if n.endswith('.router.alpha')))
    print('LORA_SCALING', MODEL.author_model.model.layers[0].self_attn.q_proj.mora.scaling)
''')
md('''
## 11. TRAIN — một run HMoRA gốc, tự resume

Cell này chạy liên tục, tự validation, checkpoint và test cuối. Không train lightweight hoặc seed khác.
Baseline validation đầu tiên đo pretrained model (B=0) trước update, giúp điều tra OpenBookQA.
Checkpoint best theo mean7, không chọn riêng OpenBookQA; patience10, eval200, cap10k.

Mỗi optimizer step dùng 3 microbatches ×4. Backward giữ nguyên **không /3** như code public.
`train/lm_loss` là mean để hiển thị; `train/backward_objective_sum` mô tả tổng đã backward trong step.
Không gọi nguyên example_train.py vì script đó không có selection/resume/tracking cần cho nghiên cứu.
Giới hạn train có hiệu lực là `train_pair_max_length=1024`; giá trị reference target512 không được
áp dụng như một hard cap riêng, đúng tokenizer cặp của code public. Điều này khác notebook01.

Sau `CHECKPOINT_COMMITTED step=200`, Drive đã có điểm resume. Có thể đóng browser với Pro+ còn CU,
nhưng runtime có thể ngắt; mở lại đúng notebook/config, A10080, Python3.12, Run all để resume.
Nếu UI chỉ mất kết nối, reconnect trước; không chạy lại cell khi backend vẫn train.
''')
code('''
print('START hmora_base_author seed=42', flush=True)
RESULT = train_author_colab(RUN_CFG, resume=CONFIG['resume'], prepared=PREPARED)
PREPARED = None
MODEL = None
import gc
gc.collect()
torch.cuda.empty_cache()
print('DONE hmora_base_author seed=42 test mean=', RESULT['test']['average_accuracy'], flush=True)
''')
md('''
## 12. Kết quả seed42 và so paper/run cũ

Giữ riêng observed test của seed42, không gọi là mean/std5seeds. Con số 64,16% là paper reference.
Nếu có result.json của run cũ, so trực tiếp cùng benchmark subsets. Không lấy validation thay test.
''')
code('''
import pandas as pd
RESULT = json.loads((Path(RUN_CFG['output']) / 'result.json').read_text())
names = ['mmlu','mmlu_pro','arc_c','arc_e','openbookqa','swag','commonsenseqa']
paper = [54.63,26.59,71.47,85.87,83.23,55.28,72.08]
old_result = PERSIST / 'qwen2_paper_v1/hmora_base/seed42/result.json'
previous = json.loads(old_result.read_text()) if old_result.exists() else None
rows = []
for name, ref in zip(names, paper):
    score = RESULT['test'][name]['selection_accuracy']*100
    rows.append({'benchmark':name, 'test_seed42_percent':score, 'paper_five_seed_mean_percent':ref,
                 'delta_pp':score-ref,
                 'notebook01_test_percent': previous['test'][name]['selection_accuracy']*100 if previous else None})
rows.append({'benchmark':'AVERAGE','test_seed42_percent':RESULT['test']['average_accuracy']*100,
             'paper_five_seed_mean_percent':64.16,'delta_pp':RESULT['test']['average_accuracy']*100-64.16,
             'notebook01_test_percent':previous['test']['average_accuracy']*100 if previous else None})
comparison = pd.DataFrame(rows)
comparison.to_csv(RUN_ROOT / 'paper_comparison_seed42.csv',index=False)
display(comparison.round(3))
print('best_step=',RESULT['best_step'],'stopped_step=',RESULT['step'])
''')
md('''
## 13. Exposure audit và thời gian thực tế

Đếm mọi training sample events tới best, không dùng task_decisions làm toàn bộ lịch sử.
Sau run này, có thể xác định OpenBookQA/task khoa học được gặp bao nhiêu lần trước best.
''')
code('''
from collections import Counter
records = [json.loads(x) for x in (Path(RUN_CFG['output']) / 'train_examples.jsonl').read_text().splitlines()]
at_best = [r for r in records if r['step'] <= RESULT['best_step']]
exposure = {
 'all_draws': len(records), 'draws_at_best':len(at_best), 'best_step':RESULT['best_step'],
 'mixtures_at_best':dict(Counter(r['mixture'] for r in at_best)),
 'tasks_at_best':dict(Counter(r['task_name'] for r in at_best)),
 'splits_at_best':dict(Counter(str(r.get('source_split')) for r in at_best)),
 'unique_original_indices_at_best':len({r['original_index'] for r in at_best if r['original_index'] is not None}),
}
write_json(RUN_ROOT / 'exposure_at_best.json', exposure)
print({k:v for k,v in exposure.items() if k!='tasks_at_best'})
print('OpenBook-name exposure:',{k:v for k,v in exposure['tasks_at_best'].items() if 'openbook' in k.lower() or 'obqa' in k.lower()})
history = [json.loads(x) for x in (Path(RUN_CFG['output']) / 'history.jsonl').read_text().splitlines()]
train_seconds = RESULT['training_seconds']
validation_seconds = sum(r.get('time/validation_seconds',0) for r in history)
print({'train_hours':train_seconds/3600,'validation_hours':validation_seconds/3600,
       'train_seconds_per_step':train_seconds/RESULT['step'],
       'excludes':'test, checkpoint I/O, some diagnostics/initial setup; read wall-clock/W&B for total'})
''')
md('''
## 13.1 Biểu đồ sau fine-tuning — đọc logs trên CPU, không train lại

Cell sau tự vẽ và lưu PNG/PDF trong output/figures: loss/validation, gap từng benchmark so paper,
entropy và utilization prompt/target ở layer0/12/27, expert cosine/CKA, gradient conflict,
effective rank và reliability. Layer nào không có quan sát thì không bịa số.
t-SNE dùng task-router probabilities của fixed TRAIN probe ở **best checkpoint được khôi phục**;
không phải thí nghiệm unseen MMLU57tasks/Figure4. Diagnostic expert similarity lấy snapshot đã lưu,
có step ghi trên hình; không gọi snapshot cuối training là best. Probe/cadence nhỏ giảm chi phí đo.
W&B chỉ nhận loss/LR/gradient norm, timing/VRAM, validation/calibration và routing/probe tổng hợp.
JSONL chi tiết vẫn đầy đủ trên Drive. Có thể vẽ lại bằng CPU sau khi model đã được giải phóng.
''')
code('''
from hmora.upstream_figures import plot_saved_run
FIGURES = plot_saved_run(RUN_CFG['output'], comparison,
                         layers=CONFIG['figures']['layers'], show=CONFIG['figures']['show'])
print('Saved PNG/PDF:', Path(RUN_CFG['output']) / 'figures')
display(pd.DataFrame(FIGURES))
''')
md('''
## 14. Đọc biểu đồ và kết thúc GPU

W&B lưu loss/LR, grad norms/conflict, routing và probes trong cùng run. JSONL chi tiết ở tracking/ trên Drive.
So train probe với validation; aux giảm không tự chứng minh expert specialization hoặc accuracy tăng.
Không đổi prompt/test để ép khớp paper. Một seed không cho độ biến thiên và không chứng minh superiority.

Khi DONE và các cell báo cáo xong, Ctrl+S, Runtime → Disconnect and delete runtime để dừng tiêu CU.
Drive còn checkpoint/result/test predictions/tracking. Chỉ đóng tab thì GPU có thể tiếp tục tính phí.

## 15. Ước lượng thời gian trước run

Run cũ BF16 với implementation khác đạt ~13,14 giây/step, dừng 2400; không dùng số đó làm
cam kết cho FP32/native mới. Giả sử 15/25/40 giây/step thì riêng 10k steps lần lượt 41,7/69,4/111,1 giờ,
chưa gồm eval/test/ghi. Đây là **kịch bản số học, không phải benchmark đã đo**.
Early stopping có thể giảm nhiều nhưng chưa biết best step trước khi chạy.
Runner in ETA sau step20/50 và mỗi validation; sau eval200 mới có tốc độ và thời gian validation thật.
CU = giờ thực tế × rate Colab đang hiển thị. Rate cũ A10080 là 8,88 CU/giờ, không đảm bảo rate mới.
Ví dụ nếu dừng ở2400 và đạt15–25 giây/step: 10–16,7 giờ chỉ train; nếu40 giây/step thì26,7 giờ.
Chạy quá giới hạn phiên cần resume, không bắt đầu lại seed từ đầu.

Nguồn: [paper](https://openreview.net/forum?id=lTkHiXeuDl),
[code đã khóa](https://github.com/LiaoMengqi/HMoRA/tree/71b45b63f58a7ca30d1ec834174eeca16587a694),
[runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html).
Trạng thái giao: CPU/offline được kiểm thử; chưa train model1.5B FP32/BF16 trên A100 để xác nhận VRAM/accuracy.
''')
nb = nbf.v4.new_notebook(cells=cells, metadata={
 'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'},
 'language_info':{'name':'python','version':'3.12'},
 'colab':{'name':'02_HMoRA_Author_Code_Base_Colab.ipynb','provenance':[],'toc_visible':True},'accelerator':'GPU'})
nbf.validate(nb)
target = ROOT / '02_HMoRA_Author_Code_Base_Colab.ipynb'
nbf.write(nb, target)
print(f'Wrote {target.name}: {len(cells)} cells, {target.stat().st_size:,} bytes')
