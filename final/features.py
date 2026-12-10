"""Feature blocks for the final model.

structured(df)            hand-built trial descriptors (counts, lengths, phase detail, ICD chapters, drug actions)
HistoryEncoder            smoothed historical success rates of the trial's drugs / diseases / ICD groups / targets
                          (an explicit, non-neural analogue of HINT's pretrained "disease risk" module)
dense(df, name)           cached sentence-encoder embeddings (see embed.py)
"""
import ast
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from common import PHASES, SEED

CACHE = Path(__file__).resolve().parent / "cache"
PHASE_DETAILS = ["early phase 1", "phase 1", "phase 1/phase 2", "phase 2", "phase 2/phase 3", "phase 3"]
ACTIONS = ["inhibitor", "antagonist", "agonist", "modulator", "blocker", "binder", "activator",
           "positive allosteric modulator", "substrate", "inducer", "other"]


def _lst(s):
    try:
        v = ast.literal_eval(s) if isinstance(s, str) else []
    except (ValueError, SyntaxError):
        v = []
    return [str(x).strip().lower() for x in v if str(x).strip()]


def _icd(s):
    codes = []
    for inner in _lst(s):
        codes += [c.upper() for c in _lst(inner)]
    return codes


def keys(df):
    """Per-trial key sets used for history features."""
    out = pd.DataFrame(index=df.index)
    out["drug"] = df.drugs.map(_lst)
    out["disease"] = df.diseases_cleaned.map(_lst)
    out["icd3"] = df.icdcodes.map(lambda s: sorted({c[:3] for c in _icd(s)}))
    out["target"] = df.drug_targets.fillna("").map(lambda s: [t for t in s.split(";") if t])
    return out


def structured(df):
    k = keys(df)
    crit = df.criteria.fillna("")
    X = pd.DataFrame(index=df.index)
    X["year"] = (df.start_year.fillna(2007) - 2007) / 3
    X["year_missing"] = df.start_year.isna().astype(float)
    for p in PHASE_DETAILS:
        X[f"pd_{p}"] = (df.phase_detail == p).astype(float)
    X["log_n_drugs"] = np.log1p(k.drug.map(len))
    X["log_n_diseases"] = np.log1p(k.disease.map(len))
    X["log_n_icd3"] = np.log1p(k.icd3.map(len))
    X["log_crit_len"] = np.log1p(crit.str.len())
    X["crit_has_exclusion"] = crit.str.lower().str.contains("exclusion").astype(float)
    X["matched_drug"] = df.matched_drugs.notna().astype(float)
    X["log_n_targets"] = np.log1p(k.target.map(len))
    X["log_n_pathways"] = np.log1p(df.drug_pathways.fillna("").map(lambda s: len([t for t in s.split(";") if t])))
    acts = df.drug_actions.fillna("").str.lower()
    for a in ACTIONS:
        X[f"act_{a}"] = acts.str.contains(a, regex=False).astype(float)
    icd_letters = df.icdcodes.map(lambda s: {c[0] for c in _icd(s)})
    for L in "ABCDEFGHIJKLMNOQRSTZ":
        X[f"icd_{L}"] = icd_letters.map(lambda s: float(L in s))
    # simple lexical markers of trial design that appear in eligibility text
    for name, pat in {"placebo": "placebo", "healthy": r"healthy (?:volunteer|subject|male|adult)",
                      "pediatric": r"\b(?:child|children|pediatric|infant)", "metastatic": "metasta",
                      "refractory": r"refractory|relapsed", "pregnan": "pregnan",
                      "ecog": r"ecog|karnofsky", "hiv": r"\bhiv\b"}.items():
        X[f"kw_{name}"] = crit.str.lower().str.contains(pat, regex=True).astype(float)
    return X


class HistoryEncoder:
    """Smoothed success rate of other trials that share a drug / disease / ICD group / target.

    For a key k with n_k labelled trials and s_k successes, rate_k = (s_k + a*prior) / (n_k + a).
    A trial gets mean/min/max over its keys plus log(1 + total history size), computed both
    phase-agnostically and within the same phase.

    mode="oof"            training rows get out-of-fold values (5-fold); evaluation rows use all of `ref`
    mode="point_in_time"  every row only sees reference trials that *started in an earlier year*
                          (what is available at test time, when all labelled trials precede 2014)
    """

    KINDS = ["drug", "disease", "icd3", "target"]

    def __init__(self, a=5.0, mode="oof", n_folds=5):
        self.a, self.mode, self.n_folds = a, mode, n_folds

    @staticmethod
    def _table(K, y, ph, kinds):
        tab = {kind: defaultdict(lambda: np.zeros(2)) for kind in kinds}
        tabp = {kind: defaultdict(lambda: np.zeros(2)) for kind in kinds}
        for i in range(len(y)):
            for kind in kinds:
                for key in K[kind].iat[i]:
                    tab[kind][key] += (y[i], 1)
                    tabp[kind][(ph[i], key)] += (y[i], 1)
        return tab, tabp

    def _encode(self, K, ph, tab, tabp, prior):
        cols = {}
        for kind in self.KINDS:
            for scope, t, keyf in [("all", tab, lambda p, k: k), ("phase", tabp, lambda p, k: (p, k))]:
                mean, mn, mx, cnt = [], [], [], []
                for keys_i, p in zip(K[kind], ph):
                    stats = [t[kind][keyf(p, k)] for k in keys_i if keyf(p, k) in t[kind]]
                    pr = prior[p] if scope == "phase" else prior["all"]
                    if stats:
                        r = [(s + self.a * pr) / (n + self.a) for s, n in stats]
                        mean.append(np.mean(r)); mn.append(min(r)); mx.append(max(r))
                        cnt.append(np.log1p(sum(n for _, n in stats)))
                    else:
                        mean.append(pr); mn.append(pr); mx.append(pr); cnt.append(0.0)
                base = np.array([prior[p] if scope == "phase" else prior["all"] for p in ph])
                cols[f"h_{kind}_{scope}_mean"] = np.array(mean) - base     # centred on the prior
                cols[f"h_{kind}_{scope}_min"] = np.array(mn) - base
                cols[f"h_{kind}_{scope}_max"] = np.array(mx) - base
                cols[f"h_{kind}_{scope}_logn"] = np.array(cnt)
        return pd.DataFrame(cols)

    def _prior(self, y, ph):
        if len(y) == 0:                               # no earlier history at all: fall back to the global rate
            y, ph = self.y, self.ph
        pr = {p: y[ph == p].mean() if (ph == p).any() else y.mean() for p in PHASES}
        pr["all"] = y.mean()
        return pr

    def fit(self, ref):
        self.ref = ref.reset_index(drop=True)
        self.K = keys(self.ref)
        self.y, self.ph = self.ref.label.values.astype(float), self.ref.phase.values
        self.yr = self.ref.start_year.fillna(2007).values
        return self

    def _encode_from(self, idx_ref, K, ph):
        Kr = self.K.iloc[idx_ref]
        tab, tabp = self._table(Kr, self.y[idx_ref], self.ph[idx_ref], self.KINDS)
        return self._encode(K, ph, tab, tabp, self._prior(self.y[idx_ref], self.ph[idx_ref]))

    def transform(self, df, is_ref=False):
        K, ph = keys(df.reset_index(drop=True)), df.phase.values
        if self.mode == "point_in_time":
            yr = df.start_year.fillna(2007).values
            out = []
            for year in np.unique(yr):
                rows = np.where(yr == year)[0]
                idx_ref = np.where(self.yr < year)[0]   # strictly earlier start year: never sees itself
                enc = self._encode_from(idx_ref, K.iloc[rows], ph[rows])
                out.append(enc.set_index(pd.Index(rows)))
            return pd.concat(out).sort_index().set_index(df.index)
        if is_ref:                                    # out-of-fold for the reference rows themselves
            out = pd.DataFrame(index=range(len(df)))
            for a, b in KFold(self.n_folds, shuffle=True, random_state=SEED).split(df):
                enc = self._encode_from(a, K.iloc[b], ph[b])
                for c in enc.columns:
                    out.loc[b, c] = enc[c].values
            return out.astype(float).set_index(df.index)
        return self._encode_from(np.arange(len(self.ref)), K, ph).set_index(df.index)


def dense(df, name="pubmedbert", blocks=("inclusion", "exclusion", "diseases", "drugs")):
    d = np.load(CACHE / f"emb_{name}.npz", allow_pickle=True)
    pos = pd.Series(np.arange(len(d["ID"])), index=d["ID"])
    i = pos.loc[df.ID].values
    return np.hstack([d[b][i] for b in blocks]).astype(np.float32)
