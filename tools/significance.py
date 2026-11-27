"""Significance tests for the classification and sign experiments (phase 1 of the improvement plan).

E2 (dense vs CNN), E3 (no-aug vs aug) and, if present, E5 arms: for each seed, both models predict
the SAME BDD100K test crops, so each seed gives an exact McNemar test on per-crop correctness. Across
the 3 seeds, a paired t-test on macro-F1 (low power with n=3; it is reported as such).
E4 real photos: homography vs affine on the same 23 annotated sign instances, exact McNemar on
success, plus the paired bootstrap CI of the normalized corner-error difference (failures excluded
from the error CI and counted, as in rsa.evaluate.sign_paired_comparison).
E1 already has paired bootstrap CIs per image in runs/E1/metrics.md and is not repeated here.

Writes runs/significance.md and runs/significance.json.
Usage: .venv/bin/python tools/significance.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rsa import evaluate, models  # noqa: E402

RUNS = 'runs'
TEST = 'cache/object_crops_test.npz'
COMPARISONS = [  # (experiment, arm a, run prefix a, arm b, run prefix b)
    ('E2', 'dense', 'dense_aug', 'cnn', 'object_cnn_aug'),
    ('E3', 'noaug', 'object_cnn_noaug', 'aug', 'object_cnn_aug'),
    ('E5', 'baseline', 'object_cnn_noaug', 'baseline+bias', 'object_cnn_noaug{s}+bias'),
]


def predict(run, x, dev):
    """run may end with '+bias' to apply the val-tuned logit bias (E5) of that run."""
    bias = run.endswith('+bias')
    run = run[:-5] if bias else run
    w = os.path.join(RUNS, run, 'best.pt')
    if not os.path.exists(w) or (bias and not os.path.exists(os.path.join(RUNS, run, 'bias.json'))):
        return None
    return models.make_crop_classifier(w, dev, logit_bias='auto' if bias else None)(x)[0]


def macro_f1(y, p, k):
    return evaluate.classification_metrics(y, p, list(range(k)))['macro_f1']


def classification_tests(extra):
    d = np.load(TEST, allow_pickle=True)
    x, y = d['x'], d['y']
    dev = models.get_device('cpu')
    k = int(y.max()) + 1
    out = []
    for exp, na, pa, nb, pb in COMPARISONS + extra:
        per_seed, fa, fb = [], [], []
        for s in (0, 1, 2):
            ya = predict(pa.format(s=f'_s{s}') if '{s}' in pa else f'{pa}_s{s}', x, dev)
            yb = predict(pb.format(s=f'_s{s}') if '{s}' in pb else f'{pb}_s{s}', x, dev)
            if ya is None or yb is None:
                continue
            m = evaluate.mcnemar_exact(ya == y, yb == y)
            per_seed.append({'seed': s, **m})
            fa.append(macro_f1(y, ya, k))
            fb.append(macro_f1(y, yb, k))
        if per_seed:
            out.append({'experiment': exp, 'a': na, 'b': nb, 'mcnemar_per_seed': per_seed,
                        'macro_f1_seed_test': evaluate.paired_seed_test(fa, fb)})
    return out


def sign_tests():
    p = os.path.join(RUNS, 'E4', 'real_trials.csv')
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    piv = df.pivot_table(index=['image', 'ref_id'], columns='model', values='success', aggfunc='first')
    piv = piv.dropna().astype(bool)
    res = {'success_mcnemar_affine_vs_homography': evaluate.mcnemar_exact(piv['affine'], piv['homography'])}
    err = df.pivot_table(index=['image', 'ref_id'], columns='model', values='corner_err_norm', aggfunc='first')
    both = err.replace([np.inf, -np.inf], np.nan).dropna()
    res['corner_err_norm_diff_homography_minus_affine'] = evaluate.paired_bootstrap_ci(
        (both['homography'] - both['affine']).values, seed=0)
    res['n_pairs_with_both_finite'] = int(len(both))
    res['n_pairs_total'] = int(len(err))
    return res


def main():
    extra = []
    e5 = os.path.join('configs', 'E5.yaml')
    if os.path.exists(e5):
        import yaml
        cfg = yaml.safe_load(open(e5))
        prefixes = cfg.get('significance_prefixes')  # optional: [[arm, run_prefix], ...] written by E5 owner
        if prefixes and len(prefixes) >= 2:
            base = prefixes[0]
            extra = [('E5', base[0], base[1], a, pref) for a, pref in prefixes[1:]]
    cls = classification_tests(extra)
    sig = sign_tests()
    out = {'classification': cls, 'signs_real_photos': sig}
    evaluate.dump_json(out, os.path.join(RUNS, 'significance.json'))
    lines = ['# Significance tests', '',
             'Exact McNemar on per-crop correctness (same BDD100K test crops, per seed); paired t-test on '
             'macro-F1 across the 3 seeds (n=3: low power, "not significant" means "not shown").', '']
    rows = []
    for c in cls:
        for s in c['mcnemar_per_seed']:
            rows.append({'experiment': c['experiment'], 'a': c['a'], 'b': c['b'], 'seed': s['seed'],
                         'acc_a': s['acc_a'], 'acc_b': s['acc_b'], 'a_wrong_b_right': s['n01_a_wrong_b_right'],
                         'a_right_b_wrong': s['n10_a_right_b_wrong'], 'mcnemar_p': s['p_value']})
    if rows:
        lines.append(evaluate.write_markdown_table(pd.DataFrame(rows)))
        lines += ['', '| experiment | a | b | macro-F1 diffs b-a per seed | mean diff | paired t p |',
                  '|---|---|---|---|---|---|']
        for c in cls:
            t = c['macro_f1_seed_test']
            lines.append(f"| {c['experiment']} | {c['a']} | {c['b']} | "
                         f"{', '.join(f'{v:+.3f}' for v in t['diffs'])} | {t['mean_diff']:+.3f} | "
                         f"{t['p_value_ttest_rel']:.3g} |")
    if sig:
        m = sig['success_mcnemar_affine_vs_homography']
        e = sig['corner_err_norm_diff_homography_minus_affine']
        lines += ['', '## E4 real photos (homography vs affine, same sign instances)', '',
                  f"- Success: affine {m['acc_a']:.3f}, homography {m['acc_b']:.3f} on {m['n_items']} instances; "
                  f"discordant: homography-only {m['n01_a_wrong_b_right']}, affine-only {m['n10_a_right_b_wrong']}; "
                  f"exact McNemar p = {m['p_value']:.3g}.",
                  f"- Normalized corner error, homography minus affine, on {sig['n_pairs_with_both_finite']} of "
                  f"{sig['n_pairs_total']} pairs where both matched: mean {e['mean']:+.4f}, "
                  f"95% CI [{e['low']:+.4f}, {e['high']:+.4f}] ({e.get('method', '')})."]
    open(os.path.join(RUNS, 'significance.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
