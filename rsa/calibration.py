"""Confidence calibration of the object CNN (E6).

Metrics on top-label (max softmax) confidence, and temperature scaling (Guo et al. 2017,
"On Calibration of Modern Neural Networks"): p = softmax(z / T) with one scalar T > 0 fitted
on VAL logits by minimizing the negative log-likelihood. T > 0 is a monotone rescaling of all
logits of a sample, so argmax (labels, accuracy, F1) never changes; only the scores do.
"""
import numpy as np
from scipy.optimize import minimize_scalar


def softmax(logits, temperature=1.0):
    """(N, K) logits -> (N, K) probabilities of softmax(logits / temperature), numerically stable."""
    z = np.asarray(logits, np.float64) / float(temperature)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def bin_stats(conf, correct, n_bins=15):
    """Equal-width bins on [0, 1]: bin m (m = 1..M) holds conf in ((m-1)/M, m/M], bin 1 also
    holds conf = 0 (the same edges as sklearn.calibration.calibration_curve, strategy='uniform').
    Returns (counts (M,), mean accuracy (M,), mean confidence (M,)); empty bins have nan means."""
    conf, correct = np.asarray(conf, np.float64), np.asarray(correct, np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.clip(np.searchsorted(edges[1:-1], conf, side='left'), 0, n_bins - 1)
    cnt = np.bincount(ids, minlength=n_bins).astype(np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        acc = np.bincount(ids, weights=correct, minlength=n_bins) / cnt
        mconf = np.bincount(ids, weights=conf, minlength=n_bins) / cnt
    return cnt, acc, mconf


def ece_mce(conf, correct, n_bins=15):
    """Expected / maximum calibration error of top-label confidence (Naeini et al. 2015, Guo et al. 2017).
    ECE = sum_m (|B_m| / N) * |acc(B_m) - conf(B_m)|; MCE = max over NON-EMPTY bins of the same gap,
    where acc(B_m) = fraction of correct predictions and conf(B_m) = mean max-prob in bin m."""
    cnt, acc, mconf = bin_stats(conf, correct, n_bins)
    nz = cnt > 0
    if not nz.any():
        return float('nan'), float('nan')
    gap = np.abs(acc[nz] - mconf[nz])
    return float((cnt[nz] / cnt.sum() * gap).sum()), float(gap.max())


def nll(probs, y, eps=1e-12):
    """Mean negative log-likelihood -log p_y (natural log)."""
    p = np.asarray(probs, np.float64)[np.arange(len(y)), np.asarray(y, np.int64)]
    return float(-np.log(np.clip(p, eps, 1.0)).mean())


def brier(probs, y):
    """Multiclass Brier score: mean over samples of sum_k (p_k - 1[y = k])^2 (range 0..2)."""
    p = np.asarray(probs, np.float64)
    onehot = np.eye(p.shape[1])[np.asarray(y, np.int64)]
    return float(((p - onehot) ** 2).sum(1).mean())


def calibration_report(logits, y, temperature=1.0, n_bins=15):
    """All E6 metrics for one set of (already bias-shifted) logits."""
    p = softmax(logits, temperature)
    pred, conf = p.argmax(1), p.max(1)
    correct = (pred == np.asarray(y)).astype(np.float64)
    e, m = ece_mce(conf, correct, n_bins)
    return {'accuracy': float(correct.mean()), 'ece': e, 'mce': m, 'nll': nll(p, y), 'brier': brier(p, y),
            'mean_confidence': float(conf.mean()), 'temperature': float(temperature)}


def fit_temperature(logits, y, log_t_bounds=(-3.0, 3.0)):
    """Scalar T > 0 minimizing NLL of softmax(logits / T) on (VAL) data. Optimized over log T
    (bounded Brent, T in [e^-3, e^3]), so T > 0 by construction. Returns T (float)."""
    z, y = np.asarray(logits, np.float64), np.asarray(y, np.int64)
    res = minimize_scalar(lambda lt: nll(softmax(z, np.exp(lt)), y), bounds=log_t_bounds,
                          method='bounded', options={'xatol': 1e-5})
    return float(np.exp(res.x))


def reliability_diagram(conf, correct, path, title='', n_bins=15):
    """Reliability diagram (accuracy vs confidence per bin, from sklearn calibration_curve with
    correctness as the binary target) plus a confidence histogram. Saved as PNG (Agg)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    correct = np.asarray(correct).astype(int)
    frac, mean_conf = calibration_curve(correct, conf, n_bins=n_bins, strategy='uniform', pos_label=1)
    e, m = ece_mce(conf, correct, n_bins)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.6, 5.6), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    a1.plot([0, 1], [0, 1], ls='--', color='0.6', lw=1, label='perfect calibration')
    a1.plot(mean_conf, frac, marker='o', color='#2a6fdb', lw=1.6, label='model')
    a1.set_ylabel('accuracy in bin')
    a1.set_xlim(0, 1)
    a1.set_ylim(0, 1)
    a1.set_title(f'{title}\nECE {e:.3f}  MCE {m:.3f}', fontsize=10)
    a1.legend(loc='upper left', fontsize=8, frameon=False)
    a2.hist(conf, bins=np.linspace(0, 1, n_bins + 1), color='#2a6fdb', alpha=0.7)
    a2.set_yscale('log')
    a2.set_xlabel('max softmax confidence')
    a2.set_ylabel('count')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return frac, mean_conf
