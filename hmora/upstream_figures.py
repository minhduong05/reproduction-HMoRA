"""CPU-only figures from saved observations; never reload or fine-tune the LLM."""
import json
from pathlib import Path
import numpy as np


def read_rows(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()] if path.exists() else []


def plot_saved_run(output, comparison, layers=(0, 12, 27), show=True):
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    out = Path(output)
    dest = out / 'figures'
    dest.mkdir(parents=True, exist_ok=True)
    result = json.loads((out / 'result.json').read_text(encoding='utf-8'))
    best = result['best_step']
    history = read_rows(out / 'history.jsonl')
    manifest = []

    def save(fig, name, scope):
        fig.tight_layout()
        for ext in ['png', 'pdf']:
            fig.savefig(dest / f'{name}.{ext}', dpi=160, bbox_inches='tight')
        manifest.append({'figure': name, 'scope': scope})
        if show:
            plt.show()
        plt.close(fig)

    def curves(ax, keys, title):
        for key, label in keys:
            rows = [r for r in history if r.get(key) is not None]
            if rows:
                ax.plot([r['global_step'] for r in rows], [r[key] for r in rows], label=label)
        ax.axvline(best, color='black', ls='--', alpha=.5, label='selected best')
        ax.set(xlabel='Optimizer step', title=title)
        if ax.lines:
            ax.legend(fontsize=7)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    curves(axes[0, 0], [('train/lm_loss', 'LM'), ('train/total_loss', 'display total')], 'Training losses')
    curves(axes[0, 1], [(f'validation/{k}', k) for k in ['mmlu','mmlu_pro','arc_c','arc_e','openbookqa','swag','commonsenseqa']], 'Validation accuracy (fraction)')
    curves(axes[1, 0], [('train/token_aux', 'raw token aux'), ('train/task_aux', 'raw task aux')], 'Native auxiliary sums (before lambda)')
    curves(axes[1, 1], [('memory/allocated_gib_now', 'allocated GiB'), ('memory/peak_allocated_gib', 'cumulative peak GiB')], 'GPU memory during run')
    save(fig, '01_training_validation', 'training trajectory; validation selects best, not test')

    frame = comparison[comparison['benchmark'] != 'AVERAGE']
    x = np.arange(len(frame))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    axes[0].bar(x-.18, frame['paper_five_seed_mean_percent'], .36, label='Paper mean, 5 runs')
    axes[0].bar(x+.18, frame['test_seed42_percent'], .36, label='This run, seed42')
    axes[0].set(ylabel='Test accuracy (%)', title='Same benchmark names; reconstructed subsets')
    axes[0].legend(fontsize=8)
    axes[1].bar(x, frame['delta_pp'], color=['#b44' if v < 0 else '#387' for v in frame['delta_pp']])
    axes[1].axhline(0, color='black', lw=.8)
    axes[1].set(ylabel='Percentage points', title='Observed minus paper')
    for ax in axes:
        ax.set_xticks(x, frame['benchmark'], rotation=40, ha='right')
    save(fig, '02_paper_comparison', 'best checkpoint test; one seed vs published five-run mean')

    def layer(name):
        import re
        m = re.search(r'(?:layer_|layers\.)(\d+)', name)
        return int(m.group(1)) if m else -1

    routing = read_rows(out / 'tracking/routing.jsonl')
    fig, ax = plt.subplots(figsize=(11, 4))
    for name in sorted({r['router'] for r in routing if layer(r['router']) in layers and 'gate_proj' in r['router']}):
        rows = [r for r in routing if r['router'] == name and r['kind'] == 'gate_all']
        if rows:
            ax.plot([r['step'] for r in rows], [r['mean_entropy'] for r in rows], label=name)
    ax.set(xlabel='Step', ylabel='Entropy (nats)', title='Gate entropy at selected layers — sampled effective batches')
    if ax.lines:
        ax.legend(fontsize=7)
    save(fig, '03_layer_entropy', 'scheduled training batches; not fixed-input layer comparison')
    for kind in ['gate_all', 'gate_prompt', 'gate_target']:
        candidates = [r for r in routing if r['kind'] == kind and 'gate_proj' in r['router'] and layer(r['router']) in layers and r['step'] <= best]
        latest = {}
        for r in candidates:
            if r['router'] not in latest or r['step'] > latest[r['router']]['step']:
                latest[r['router']] = r
        rows = sorted(latest.values(), key=lambda r: layer(r['router']))
        if rows:
            fig, ax = plt.subplots(figsize=(9, 3))
            im = ax.imshow([r['selection_fraction'] for r in rows], vmin=0, aspect='auto', cmap='viridis')
            ax.set_yticks(range(len(rows)), [f"{r['router']} @ step{r['step']}" for r in rows])
            ax.set(xlabel='Expert index (0-based)', title=f'{kind}: top-k selection share, each row sums to 1')
            fig.colorbar(im, ax=ax)
            save(fig, f'04_utilization_{kind}', 'latest scheduled observation at/before best; each row labels its step')

    experts = read_rows(out / 'tracking/experts.jsonl')
    latest = {}
    for r in experts:
        if layer(r['module']) in layers and 'gate_proj' in r['module'] and r['step'] > latest.get(r['module'], {}).get('step', -1):
            latest[r['module']] = r
    for i, r in enumerate(latest.values()):
        if r.get('zero_output_experts'):
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, key in zip(axes, ['cosine', 'linear_cka']):
            im = ax.imshow(r[key], vmin=-1 if key == 'cosine' else 0, vmax=1, cmap='coolwarm')
            ax.set(title=f"{key}: layer{layer(r['module'])}, step{r['step']}", xlabel='Expert', ylabel='Expert')
            fig.colorbar(im, ax=ax)
        save(fig, f'05_expert_similarity_{i}', 'latest saved clean expert outputs, not necessarily best checkpoint; different inputs across times')

    gradients = read_rows(out / 'tracking/gradient_conflict.jsonl')
    fig, ax = plt.subplots(figsize=(10, 4))
    for group in sorted({r['group'] for r in gradients}):
        rows = [r for r in gradients if r['group'] == group and r.get('cosine') is not None]
        if rows:
            ax.plot([r['step'] for r in rows], [r['cosine'] for r in rows], '.-', label=group)
    ax.axhline(0, color='black', lw=.8)
    ax.set(xlabel='Step', ylabel='Cosine', title='LM vs weighted auxiliary gradients — representative tensor subset', ylim=(-1.05,1.05))
    if len(ax.lines) > 1:
        ax.legend(fontsize=7)
    save(fig, '06_gradient_conflict', 'subset gradients; not full-model gradient cosine')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name in ['openbookqa', 'mmlu', 'mmlu_pro']:
        bins = result['test'][name].get('calibration', {}).get('bins', [])
        bins = [b for b in bins if b['count']]
        if bins:
            axes[0].plot([b['confidence'] for b in bins], [b['accuracy'] for b in bins], '.-', label=name)
    axes[0].plot([0,1], [0,1], '--', color='gray')
    axes[0].set(xlabel='Mean option confidence', ylabel='Accuracy', title='Best-checkpoint reliability (no calibration fitting)')
    if len(axes[0].lines) > 1:
        axes[0].legend()
    ranks = read_rows(out / 'tracking/ranks.jsonl')
    for name in sorted({r['module'] for r in ranks if layer(r['module']) in layers and 'gate_proj' in r['module']}):
        subset = [r for r in ranks if r['module'] == name]
        steps = sorted({r['step'] for r in subset})
        axes[1].plot(steps, [np.mean([r['effective_rank'] for r in subset if r['step'] == s]) for s in steps], '.-', label=f'layer{layer(name)}')
    axes[1].set(xlabel='Step', ylabel='Mean effective rank', title='Clean BA spectrum at selected layers (unscaled)')
    if axes[1].lines:
        axes[1].legend()
    save(fig, '07_calibration_rank', 'test option confidence and scheduled expert spectra; no inference-time calibration')

    path = out / 'tracking/best_checkpoint_probe.json'
    if path.exists():
        probe = json.loads(path.read_text(encoding='utf-8'))
        names = sorted(probe['probabilities'], key=layer)
        if names:
            name = names[-1]
            p = np.asarray(probe['probabilities'][name])
            if len(p) >= 8 and np.any(np.std(p, axis=0) > 0):
                xy = TSNE(n_components=2, perplexity=min(10, (len(p)-1)/3), init='random', random_state=42,
                          max_iter=750, learning_rate='auto').fit_transform(p)
                fig, ax = plt.subplots(figsize=(7, 5))
                labels = [r['mixture'] for r in probe['rows']]
                for label in sorted(set(labels)):
                    mask = np.array([x == label for x in labels])
                    ax.scatter(xy[mask,0], xy[mask,1], label=label, alpha=.8)
                ax.set(title=f'Best step{best}: {name}\nFixed TRAIN probe, colored by mixture — not paper MMLU Fig4')
                ax.legend()
                save(fig, '08_best_train_probe_tsne', 'exploratory 2D embedding; small fixed train probe, not unseen-task separation evidence')
    (dest / 'figure_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest
