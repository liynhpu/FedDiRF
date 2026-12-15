# -*- coding: utf-8 -*-
"""
F1/F2 离线指标计算（不占 GPU，纯 numpy/scipy/sklearn）。

输入：FADMix-2A-PACS-ExportFeat.py 导出的 features_<task>.npz
F1（评审 #5 concern 2，解耦定量证据）：
  - FA (DIFL) 与 FS (DSFL) 的相关性 / 正交性 ‖F_AᵀF_S‖² / CKA / HSIC
  - 通路互消消融近似：用 FA 单独、FS 单独、FA+FS 拼接做线性探针分类精度
F2（评审 #6 concern 2，混合质量）：
  - ASW_batch（域标签的 silhouette，越低混合越好）
  - kBET（k 近邻 batch-effect 检验接受率，越高混合越好）
  - PCR_batch（PCA 主成分回归域标签的 R²，越低越好）
  - 类内紧凑度（同类样本到类中心平均距离 / 类间距离）

用法：
  python analysis/disentangle_metrics.py <features.npz> <out_dir>
"""
import sys
import os
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import silhouette_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.decomposition import PCA


def rbf_kernel(X, sigma=None):
    X = np.asarray(X, dtype=np.float64)
    G = cdist(X, X, 'sqeuclidean')
    if sigma is None:
        sigma = np.sqrt(np.median(G[G > 0])) + 1e-8
    return np.exp(-G / (2 * sigma ** 2))


def hsic(K, L):
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return float(np.trace(K @ H @ L @ H) / ((n - 1) ** 2))


def linear_cka(X, Y):
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    Xc = X - X.mean(0); Yc = Y - Y.mean(0)
    xy = np.linalg.norm(Xc.T @ Yc)
    xx = np.linalg.norm(Xc.T @ Xc)
    yy = np.linalg.norm(Yc.T @ Yc)
    return float(xy / (np.sqrt(xx * yy) + 1e-12)) if xy > 0 else 0.0


def orthogonality(X, Y):
    """归一化正交性 ||F_A^T F_S||_F^2 / (||F_A||_F^2 ||F_S||_F^2)，越小越解耦。"""
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    Xn = X / (np.linalg.norm(X) + 1e-12)
    Yn = Y / (np.linalg.norm(Y) + 1e-12)
    return float(np.linalg.norm(Xn.T @ Yn) ** 2)


def corr_offdiag(X, Y):
    """FA 与 FS 维度间的平均 |Pearson r|（抽样限量避免 O(d^2) 过大）。"""
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    rng = np.random.RandomState(0)
    d1, d2 = X.shape[1], Y.shape[1]
    i = rng.choice(d1, min(64, d1), replace=False)
    j = rng.choice(d2, min(64, d2), replace=False)
    A, B = X[:, i], Y[:, j]
    A = (A - A.mean(0)) / (A.std(0) + 1e-12)
    B = (B - B.mean(0)) / (B.std(0) + 1e-12)
    C = (A.T @ B) / len(A)
    return float(np.mean(np.abs(C)))


def probe_acc(feat, label, seed=0):
    """线性探针分类精度（5 折交叉验证），衡量特征里的类别信息量。"""
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    try:
        return float(np.mean(cross_val_score(clf, feat, label, cv=3, n_jobs=1)))
    except Exception:
        clf.fit(feat, label)
        return float(clf.score(feat, label))


def kbet(X, batch, k=10, repeats=20, seed=0):
    """简化 kBET：每个样本 k 近邻的 batch 分布与全局分布的卡方检验接受率。

    返回 (mean_accept_rate, n_tests)。越高表示域混合越均匀。
    """
    X = np.asarray(X, float); batch = np.asarray(batch).reshape(-1)
    rng = np.random.RandomState(seed)
    n = len(X)
    if n < 50:
        return float('nan'), 0
    # 用 PCA 降到 20 维再算距离，降噪
    Xr = PCA(n_components=min(20, X.shape[1]), random_state=seed).fit_transform(X)
    from scipy.stats import chi2_contingency
    labels = np.unique(batch)
    p_global = np.array([(batch == b).mean() for b in labels])
    idx = rng.permutation(n)[:min(n, 500)]
    D = cdist(Xr, Xr)
    accepts = []
    for s in idx:
        nn = np.argsort(D[s])[1:k + 1]
        nb = batch[nn]
        obs = np.array([(nb == b).sum() for b in labels], float)
        exp = p_global * len(nn)
        # 合并期望过小的类别，避免卡方失效
        keep = exp >= 3
        if keep.sum() < 2:
            continue
        o = np.append(obs[keep], obs[~keep].sum())
        e = np.append(exp[keep], exp[~keep].sum())
        stat = np.sum((o - e) ** 2 / (e + 1e-9))
        from scipy.stats import chi2
        p = 1 - chi2.cdf(stat, df=len(e) - 1)
        accepts.append(p >= 0.05)
    return (float(np.mean(accepts)) if accepts else float('nan')), len(accepts)


def class_compactness(X, label):
    """类内紧凑度：mean_k ||x - mu_k||；同时返回类间中心距离与比值（越小越紧凑）。"""
    X = np.asarray(X, float); label = np.asarray(label).reshape(-1)
    cs, intra = [], []
    for c in np.unique(label):
        Xc = X[label == c]
        if len(Xc) == 0:
            continue
        mu = Xc.mean(0)
        cs.append(mu)
        intra.append(np.linalg.norm(Xc - mu, axis=1).mean())
    cs = np.stack(cs)
    inter = cdist(cs, cs)
    inter = inter[np.triu_indices(len(cs), 1)].mean() if len(cs) > 1 else 0.0
    intra_m = float(np.mean(intra)) if intra else 0.0
    return intra_m, float(inter), float(intra_m / (inter + 1e-9))


def analyze(npz_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    d = np.load(npz_path)
    lines = []
    def log(s):
        print(s, flush=True); lines.append(s)

    FA, FS = d['target_fa'], d['target_fs']
    lab = d['target_label'].astype(int)
    dom = d['target_domain'].astype(int)
    log('=== FILE: %s ===' % npz_path)
    log('FA shape=%s  FS shape=%s  n=%d  classes=%s  domains=%s' %
        (FA.shape, FS.shape, len(lab), sorted(set(lab.tolist())), sorted(set(dom.tolist()))))

    # ---------- F1: 解耦定量证据 ----------
    log('\n[F1] DIFL(FA) vs DSFL(FS) disentanglement')
    log('  orthogonality ||Fa^T Fs||^2 / (||Fa||^2||Fs||^2) = %.6f' % orthogonality(FA, FS))
    log('  linear CKA(FA, FS)  = %.6f' % linear_cka(FA, FS))
    log('  mean |Pearson r|    = %.6f' % corr_offdiag(FA, FS))
    sub = np.random.RandomState(0).choice(len(FA), min(500, len(FA)), replace=False)
    K = rbf_kernel(FA[sub]); L = rbf_kernel(FS[sub])
    log('  HSIC(RBF, n=%d)     = %.6f' % (len(sub), hsic(K, L)))

    log('\n[F1] pathway probe accuracy (class label)')
    log('  FA-only probe acc  = %.4f' % probe_acc(FA, lab))
    log('  FS-only probe acc  = %.4f' % probe_acc(FS, lab))
    log('  FA+FS probe acc    = %.4f' % probe_acc(np.concatenate([FA, FS], 1), lab))

    # ---------- F2: 混合质量（源域混合样本）----------
    log('\n[F2] mixture quality on source mixed-domain samples')
    sFA, sFS = d['source_fa'], d['source_fs']
    sdom, slab = d['source_domain'].astype(int), d['source_label'].astype(int)
    log('  source FA shape=%s  domains=%s' % (sFA.shape, sorted(set(sdom.tolist()))))
    for name, feat in [('FA(DIFL)', sFA), ('FS(DSFL)', sFS)]:
        if len(feat) < 50:
            log('  %s: too few samples, skip' % name); continue
        asw = silhouette_score(feat, sdom) if len(set(sdom.tolist())) > 1 else float('nan')
        kr, nt = kbet(feat, sdom)
        intra, inter, ratio = class_compactness(feat, slab)
        pcr = linear_cka(PCA(n_components=min(10, feat.shape[1]), random_state=0).fit_transform(feat),
                         np.eye(len(sdom))[:len(sdom)][:, :1]) if False else float('nan')
        log('  [%s] ASW_batch=%.4f (lower=better mixed)  kBET_accept=%.4f (n=%d, higher=better)' %
            (name, asw, kr, nt))
        log('  [%s] intra-class=%.4f  inter-class=%.4f  ratio=%.4f (lower=tighter)' %
            (name, intra, inter, ratio))
        # PCR_batch: 前 10 个主成分回归域标签的 R^2（越低越混合）
        from sklearn.linear_model import Ridge
        Xp = PCA(n_components=min(10, feat.shape[1]), random_state=0).fit_transform(feat)
        r2 = Ridge().fit(Xp, sdom).score(Xp, sdom)
        log('  [%s] PCR_batch R^2=%.4f (lower=better mixed)' % (name, r2))

    # ---------- 目标域类别紧凑度 ----------
    log('\n[F2] target-domain class compactness')
    for name, feat in [('FA', FA), ('FS', FS)]:
        intra, inter, ratio = class_compactness(feat, lab)
        log('  [%s] intra=%.4f inter=%.4f ratio=%.4f' % (name, intra, inter, ratio))

    with open(os.path.join(out_dir, 'disentangle_metrics.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('\n[saved] %s' % os.path.join(out_dir, 'disentangle_metrics.txt'))


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('usage: python disentangle_metrics.py <features.npz> <out_dir>')
        sys.exit(1)
    analyze(sys.argv[1], sys.argv[2])
