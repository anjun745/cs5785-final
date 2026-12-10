"""Shared code for the CS5785 final project.

* data loading
* the Midterm Part 2 model (pooled phase-augmented logistic regression on field-wise TF-IDF),
  copied unchanged from the midterm notebook so that its predictions can be reproduced exactly
* evaluation helpers (log loss, ROC-AUC, PR-AUC, F1, Brier, ECE, bootstrap CIs)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "part1"          # part1 and part2 outcome files are byte-identical
PHASES = ["I", "II", "III"]
REASONS = ["Safety", "Funding", "Efficacy", "Recruitment", "Other"]
SEED = 42


def load():
    tr = pd.read_csv(DATA / "outcome_train.csv")
    va = pd.read_csv(DATA / "outcome_val.csv")
    te = pd.read_csv(DATA / "outcome_test.csv")
    return tr, va, te


# ----------------------------------------------------------------------------------------------
# Midterm Part 2 model (verbatim logic from CS5785_Midterm.ipynb, section 2.3-2.5)
# ----------------------------------------------------------------------------------------------
def tfidf_bi():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100000, sublinear_tf=True,
                           stop_words="english")


def icd_text(df):  # E11.65 -> "E11 E11.65" so related codes share a token
    return df.icdcodes.fillna("").str.replace(r"([A-Z][0-9]{2})\.", r"\1 \1.", regex=True)


class FieldFeaturizer:
    """Separate TF-IDF per field (criteria 1-2-grams, diseases, drugs, ICD codes), weighted and stacked."""

    def __init__(self, weights=None):
        self.w = weights or {"criteria": 1.0, "diseases": 0.5, "drugs": 0.5, "icd": 0.5}

    @staticmethod
    def _get(df, k):
        return {"criteria": df.criteria, "diseases": df.diseases_cleaned, "drugs": df.drugs,
                "icd": icd_text(df)}[k].fillna("")

    def fit(self, df):
        self.v = {"criteria": tfidf_bi(),
                  "diseases": TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                  "drugs": TfidfVectorizer(min_df=2, sublinear_tf=True),
                  "icd": TfidfVectorizer(min_df=2, token_pattern=r"[A-Z][0-9]{2}(?:\.[0-9A-Z]+)?",
                                         lowercase=False)}
        for k, v in self.v.items():
            v.fit(self._get(df, k))
        return self

    def transform(self, df):
        return sp.hstack([self.w[k] * v.transform(self._get(df, k)) for k, v in self.v.items()]).tocsr()


def phase_augment(X, ph_arr):
    """[shared | phase-I copy | phase-II copy | phase-III copy | phase one-hot]  (Daume III, 2007)"""
    X = sp.csr_matrix(X)
    blocks = [X] + [sp.diags((ph_arr == p).astype(float)) @ X for p in PHASES]
    onehot = sp.csr_matrix(np.column_stack([(ph_arr == p).astype(float) for p in PHASES]))
    return sp.hstack(blocks + [onehot]).tocsr()


class PooledPhaseLR:
    """The selected Midterm model: one L2-LR over all phases with shared + phase-specific weights."""

    def __init__(self, C=1.0, class_weight=None):
        self.C, self.cw = C, class_weight

    def fit(self, df):
        self.f = FieldFeaturizer().fit(df)
        self.m = LogisticRegression(C=self.C, max_iter=5000, solver="liblinear", class_weight=self.cw).fit(
            phase_augment(self.f.transform(df), df.phase.values), df.label)
        return self

    def predict_proba(self, df):
        return self.m.predict_proba(phase_augment(self.f.transform(df), df.phase.values))[:, 1]


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
def ece(y, p, n_bins=10):
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y), np.asarray(p)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean()
               for b in range(n_bins) if (bins == b).any())


def metrics(y, p, thr=0.5):
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return {"Log Loss": log_loss(y, p, labels=[0, 1]), "ROC-AUC": roc_auc_score(y, p),
            "PR-AUC": average_precision_score(y, p), "F1": f1_score(y, p >= thr, zero_division=0),
            "Brier": brier_score_loss(y, p), "ECE": ece(y, p)}


def phase_metrics(df, p, keys=("Log Loss", "ROC-AUC", "PR-AUC", "F1")):
    """Per-phase metrics plus the unweighted phase mean (the midterm reporting convention) and pooled."""
    p = pd.Series(np.asarray(p), index=df.index)
    rows = {ph: metrics(df.label[df.phase == ph], p[df.phase == ph]) for ph in PHASES}
    out = pd.DataFrame(rows).T
    out.loc["mean"] = out.mean()
    out.loc["pooled"] = pd.Series(metrics(df.label, p))
    return out[list(keys)]


def bootstrap_ci(y, p, fn, n=2000, seed=SEED, alpha=0.05):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], p[i]))
    return np.quantile(vals, [alpha / 2, 1 - alpha / 2])


# ----------------------------------------------------------------------------------------------
# Label (prior) shift
# ----------------------------------------------------------------------------------------------
def prior_shift(p, pi_src, pi_tgt):
    """Bayes-correct posteriors trained under class prior pi_src to a new prior pi_tgt
    (adds log-odds(pi_tgt) - log-odds(pi_src) to every logit)."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    lo = np.log(p / (1 - p)) + np.log(pi_tgt / (1 - pi_tgt)) - np.log(pi_src / (1 - pi_src))
    return 1 / (1 + np.exp(-lo))


def em_prior(p, pi_src, n_iter=200, tol=1e-7):
    """Saerens, Latinne & Decaestecker (2002): EM estimate of the class prior of an unlabeled target
    set from posteriors of a model trained under prior pi_src. Uses only target *features*."""
    pi = pi_src
    for _ in range(n_iter):
        new = prior_shift(p, pi_src, pi).mean()
        if abs(new - pi) < tol:
            break
        pi = new
    return pi


def adapt_by_phase(df_tgt, p, pi_src_by_phase, damp=1.0):
    """EM prior adaptation separately per phase; damp in [0,1] shrinks the log-odds correction."""
    p = np.asarray(p, dtype=float).copy()
    out, est = p.copy(), {}
    for ph in PHASES:
        m = (df_tgt.phase == ph).values
        if not m.any():
            continue
        ps = pi_src_by_phase[ph]
        pt = em_prior(p[m], ps)
        lo = np.log(pt / (1 - pt)) - np.log(ps / (1 - ps))
        pt_d = 1 / (1 + np.exp(-(np.log(ps / (1 - ps)) + damp * lo)))
        out[m], est[ph] = prior_shift(p[m], ps, pt_d), pt
    return out, est


# ----------------------------------------------------------------------------------------------
# Test-like validation: importance weights from nearest-neighbour similarity
# ----------------------------------------------------------------------------------------------
def nn_similarity(ref, df, featurizer=None):
    """Max cosine similarity (field-wise TF-IDF) of every row of df to any row of ref."""
    from sklearn.preprocessing import normalize
    f = featurizer or FieldFeaturizer().fit(ref)
    A, B = normalize(f.transform(ref)), normalize(f.transform(df))
    return np.asarray((B @ A.T).max(1).todense()).ravel()


def similarity_weights(sim_val, sim_test, n_bins=8, clip=5.0):
    """Histogram density ratio p_test(s)/p_val(s) on quantile bins of the validation similarity;
    reweights validation so that its train-similarity profile matches the test set (covariate-shift
    importance weighting; uses test *features* only)."""
    edges = np.quantile(sim_val, np.linspace(0, 1, n_bins + 1)); edges[0], edges[-1] = -np.inf, np.inf
    bv, bt = np.digitize(sim_val, edges[1:-1]), np.digitize(sim_test, edges[1:-1])
    pv = np.bincount(bv, minlength=n_bins) / len(bv); pt = np.bincount(bt, minlength=n_bins) / len(bt)
    w = np.clip(pt[bv] / np.maximum(pv[bv], 1e-9), 0, clip)
    return w / w.mean()


def weighted_phase_ll(df, p, w):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6); y = df.label.values; w = np.asarray(w)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return np.mean([np.average(ll[(df.phase == ph).values], weights=w[(df.phase == ph).values]) for ph in PHASES])
