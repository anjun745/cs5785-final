"""Model zoo for Part 2.  Every model exposes  fit(df) -> self  and  predict_proba(df) -> P(success).

TextLR        the Midterm model (pooled phase-augmented LR on field-wise TF-IDF)
MultiViewLR   pooled phase-augmented LR on TF-IDF + dense embeddings + structured + history blocks
GBM           LightGBM on structured + history + PCA(embeddings) + out-of-fold TextLR score (stacking)
ComponentNet  PyTorch: one encoder per trial component (inclusion, exclusion, disease, drug, tabular),
              an interaction MLP and phase-specific output heads; a light-weight, non-graph cousin of HINT
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from common import PHASES, SEED, FieldFeaturizer, PooledPhaseLR, phase_augment
from features import HistoryEncoder, dense, structured

PHASE_ID = {p: i for i, p in enumerate(PHASES)}


class TabularBlock:
    """structured + history features, standardised; history encoder fitted on the training frame."""

    def __init__(self, history_mode="point_in_time", use_history=True, use_struct=True, drop_year=False):
        self.mode, self.use_h, self.use_s, self.drop_year = history_mode, use_history, use_struct, drop_year

    def _raw(self, df, is_ref):
        parts = []
        if self.use_s:
            s = structured(df)
            parts.append(s.drop(columns=["year", "year_missing"]) if self.drop_year else s)
        if self.use_h:
            parts.append(self.h.transform(df, is_ref=is_ref))
        return pd.concat(parts, axis=1)

    def fit_transform(self, df):
        if self.use_h:
            self.h = HistoryEncoder(mode=self.mode).fit(df)
        X = self._raw(df, True)
        self.cols = X.columns
        self.sc = StandardScaler().fit(X.values)
        return self.sc.transform(X.values)

    def transform(self, df):
        return self.sc.transform(self._raw(df, False)[self.cols].values)


class TextLR(PooledPhaseLR):
    pass


def oof_text_lr(df, C=1.0, n_folds=5):
    """Out-of-fold TextLR predictions for the rows of df (used as a stacking feature)."""
    oof = np.zeros(len(df))
    for a, b in StratifiedKFold(n_folds, shuffle=True, random_state=SEED).split(df, df.label):
        oof[b] = TextLR(C).fit(df.iloc[a]).predict_proba(df.iloc[b])
    return oof


class MultiViewLR:
    def __init__(self, C=0.3, w_text=1.0, w_dense=0.5, w_tab=0.5, emb="pubmedbert", history_mode="point_in_time",
                 use_history=True, use_struct=True, sample_weight=None):
        self.C, self.w = C, (w_text, w_dense, w_tab)
        self.emb, self.tab = emb, TabularBlock(history_mode, use_history, use_struct)
        self.sample_weight = sample_weight

    def _X(self, df, fit=False):
        blocks = []
        if self.w[0]:
            if fit:
                self.f = FieldFeaturizer().fit(df)
            blocks.append(self.w[0] * self.f.transform(df))
        if self.w[1]:
            D = dense(df, self.emb)
            if fit:
                self.dsc = StandardScaler().fit(D)
            blocks.append(sp.csr_matrix(self.w[1] * self.dsc.transform(D) / np.sqrt(D.shape[1] / 64)))
        if self.w[2]:
            T = self.tab.fit_transform(df) if fit else self.tab.transform(df)
            blocks.append(sp.csr_matrix(self.w[2] * T))
        return phase_augment(sp.hstack(blocks).tocsr(), df.phase.values)

    def fit(self, df):
        sw = self.sample_weight(df) if self.sample_weight else None
        self.m = LogisticRegression(C=self.C, max_iter=5000, solver="liblinear").fit(self._X(df, True), df.label,
                                                                                    sample_weight=sw)
        return self

    def predict_proba(self, df):
        return self.m.predict_proba(self._X(df))[:, 1]


class GBM:
    def __init__(self, emb="pubmedbert", n_pca=16, stack_text=True, history_mode="point_in_time",
                 use_history=True, params=None, n_estimators=None, sample_weight=None):
        self.emb, self.n_pca, self.stack = emb, n_pca, stack_text
        self.tab = TabularBlock(history_mode, use_history)
        self.n_estimators, self.sample_weight = n_estimators, sample_weight
        self.params = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_child_samples=40,
                           feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                           verbose=-1, seed=SEED, num_threads=8)
        self.params.update(params or {})

    def _X(self, df, fit=False):
        parts = [self.tab.fit_transform(df) if fit else self.tab.transform(df),
                 np.array([[PHASE_ID[p]] for p in df.phase])]
        if self.n_pca:
            D = dense(df, self.emb)
            if fit:
                self.pca = [PCA(self.n_pca, random_state=SEED).fit(D[:, i * 768:(i + 1) * 768])
                            for i in range(D.shape[1] // 768)] if D.shape[1] % 768 == 0 else \
                           [PCA(self.n_pca, random_state=SEED).fit(D[:, i * 384:(i + 1) * 384])
                            for i in range(D.shape[1] // 384)]
            w = D.shape[1] // len(self.pca)
            parts += [p.transform(D[:, i * w:(i + 1) * w]) for i, p in enumerate(self.pca)]
        if self.stack:
            if fit:
                parts.append(oof_text_lr(df)[:, None])
                self.text = TextLR(1.0).fit(df)
            else:
                parts.append(self.text.predict_proba(df)[:, None])
        return np.hstack(parts)

    def fit(self, df):
        import lightgbm as lgb
        X, y = self._X(df, True), df.label.values
        sw = self.sample_weight(df) if self.sample_weight else None
        n = self.n_estimators
        if n is None:                                  # pick the number of trees on an inner 15% split
            a, b = train_test_split(np.arange(len(y)), test_size=0.15, stratify=y, random_state=SEED)
            m = lgb.train(self.params, lgb.Dataset(X[a], y[a], weight=None if sw is None else sw[a]), 3000,
                          valid_sets=[lgb.Dataset(X[b], y[b])],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            n = int(m.best_iteration / 0.85)
        self.best_n = n
        self.m = lgb.train(self.params, lgb.Dataset(X, y, weight=sw), n)
        return self

    def predict_proba(self, df):
        return self.m.predict(self._X(df))


class _Net(nn.Module):
    def __init__(self, d_text, n_text, d_tab, h=64, hid=128, drop=0.3):
        super().__init__()
        self.text = nn.ModuleList([nn.Sequential(nn.Dropout(0.1), nn.Linear(d_text, h), nn.GELU())
                                   for _ in range(n_text)])
        self.tab = nn.Sequential(nn.Linear(d_tab, h), nn.GELU())
        self.phase_emb = nn.Embedding(3, h)
        self.inter = nn.Sequential(nn.Dropout(drop), nn.Linear(h * (n_text + 2), hid), nn.GELU(), nn.Dropout(drop))
        self.head_shared = nn.Linear(hid, 1)
        self.head_phase = nn.Linear(hid, 3)            # phase-specific heads (one output per phase)
        self.d_text = d_text

    def forward(self, xt, xtab, ph):
        zs = [enc(xt[:, i * self.d_text:(i + 1) * self.d_text]) for i, enc in enumerate(self.text)]
        z = self.inter(torch.cat(zs + [self.tab(xtab), self.phase_emb(ph)], 1))
        return self.head_shared(z).squeeze(1) + self.head_phase(z).gather(1, ph[:, None]).squeeze(1)


class ComponentNet:
    def __init__(self, emb="pubmedbert", n_seeds=5, epochs=60, lr=1e-3, wd=1e-2, h=64, hid=128, drop=0.3,
                 history_mode="point_in_time", use_history=True, use_text=True, sample_weight=None):
        self.emb, self.n_seeds, self.epochs, self.lr, self.wd = emb, n_seeds, epochs, lr, wd
        self.h, self.hid, self.drop, self.use_text = h, hid, drop, use_text
        self.tab = TabularBlock(history_mode, use_history)
        self.sample_weight = sample_weight

    def _tensors(self, df, fit=False):
        T = self.tab.fit_transform(df) if fit else self.tab.transform(df)
        D = dense(df, self.emb) if self.use_text else np.zeros((len(df), 1), np.float32)
        ph = np.array([PHASE_ID[p] for p in df.phase])
        return (torch.tensor(D, dtype=torch.float32), torch.tensor(T, dtype=torch.float32),
                torch.tensor(ph, dtype=torch.long))

    def _train_one(self, seed, D, T, ph, y, w):
        torch.manual_seed(seed)
        d_text = 768 if D.shape[1] % 768 == 0 and D.shape[1] > 1 else (384 if D.shape[1] > 1 else 1)
        net = _Net(d_text, D.shape[1] // d_text, T.shape[1], self.h, self.hid, self.drop)
        idx = np.arange(len(y))
        a, b = train_test_split(idx, test_size=0.1, stratify=y.numpy(), random_state=seed)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
        lossf = nn.BCEWithLogitsLoss(reduction="none")
        best, best_state, bad = np.inf, None, 0
        g = torch.Generator().manual_seed(seed)
        for ep in range(self.epochs):
            net.train()
            perm = torch.tensor(a)[torch.randperm(len(a), generator=g)]
            for i in range(0, len(perm), 128):
                j = perm[i:i + 128]
                opt.zero_grad()
                loss = (lossf(net(D[j], T[j], ph[j]), y[j]) * w[j]).mean()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = lossf(net(D[b], T[b], ph[b]), y[b]).mean().item()
            if vl < best - 1e-4:
                best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 8:
                    break
        net.load_state_dict(best_state)
        return net.eval()

    def fit(self, df):
        torch.set_num_threads(8)
        D, T, ph = self._tensors(df, True)
        y = torch.tensor(df.label.values, dtype=torch.float32)
        w = torch.tensor(self.sample_weight(df) if self.sample_weight else np.ones(len(df)), dtype=torch.float32)
        w = w / w.mean()
        self.nets = [self._train_one(SEED + s, D, T, ph, y, w) for s in range(self.n_seeds)]
        return self

    def predict_proba(self, df):
        D, T, ph = self._tensors(df)
        with torch.no_grad():
            logits = torch.stack([n(D, T, ph) for n in self.nets]).mean(0)
        return torch.sigmoid(logits).numpy()


class DenseLR:
    """Phase-augmented L2-LR on standardised sentence-encoder embeddings only."""

    def __init__(self, C=0.01, emb="pubmedbert"):
        self.C, self.emb = C, emb

    def fit(self, df):
        D = dense(df, self.emb)
        self.sc = StandardScaler().fit(D)
        self.m = LogisticRegression(C=self.C, max_iter=3000).fit(
            phase_augment(self.sc.transform(D), df.phase.values), df.label)
        return self

    def predict_proba(self, df):
        return self.m.predict_proba(phase_augment(self.sc.transform(dense(df, self.emb)), df.phase.values))[:, 1]


class TabLR:
    """Phase-augmented L2-LR on structured + historical-success features only."""

    def __init__(self, C=0.1, history_mode="point_in_time", use_history=True):
        self.C, self.tab = C, TabularBlock(history_mode, use_history)

    def fit(self, df):
        self.m = LogisticRegression(C=self.C, max_iter=3000).fit(
            phase_augment(self.tab.fit_transform(df), df.phase.values), df.label)
        return self

    def predict_proba(self, df):
        return self.m.predict_proba(phase_augment(self.tab.transform(df), df.phase.values))[:, 1]


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class Stack:
    """Stacked generalisation (Wolpert, 1992).

    Level 1: each base model is fit on 4/5 of the training rows and predicts the held-out 1/5 (5-fold OOF),
             then refit on all rows to predict new trials.
    Level 2: phase-augmented L2-LR on the base-model logits -> learns per phase how much to trust each view,
             and doubles as a calibration layer.
    """

    def __init__(self, bases, C=1.0, n_folds=5, cv="random", min_train=1500):
        self.bases, self.C, self.n_folds = bases, C, n_folds        # bases: {name: factory}
        self.cv, self.min_train = cv, min_train

    def _Z(self, P, ph):
        return phase_augment(_logit(P), ph)

    def _splits(self, df):
        if self.cv == "random":
            return list(StratifiedKFold(self.n_folds, shuffle=True, random_state=SEED).split(df, df.label))
        # forward chaining: each block of start years is predicted by models trained on strictly earlier years
        yr = df.start_year.fillna(df.start_year.median()).values
        years = np.sort(np.unique(yr))
        first = next(y for y in years if (yr < y).sum() >= self.min_train)
        blocks, cur = [], []
        for y in years[years >= first]:                         # group years so each block has >= 400 trials
            cur.append(y)
            if np.isin(yr, cur).sum() >= 400:
                blocks.append(cur); cur = []
        if cur:
            blocks[-1] += cur
        return [(np.where(yr < min(b))[0], np.where(np.isin(yr, b))[0]) for b in blocks]

    def fit(self, df):
        df = df.reset_index(drop=True)
        P = np.full((len(df), len(self.bases)), np.nan)
        for a, b in self._splits(df):
            for j, make in enumerate(self.bases.values()):
                P[b, j] = make().fit(df.iloc[a]).predict_proba(df.iloc[b])
        have = ~np.isnan(P).any(1)
        self.oof = pd.DataFrame(P, columns=list(self.bases))
        self.meta = LogisticRegression(C=self.C, max_iter=3000).fit(self._Z(P[have], df.phase.values[have]),
                                                                   df.label.values[have])
        self.models = {k: make().fit(df) for k, make in self.bases.items()}
        return self

    def base_predictions(self, df):
        return pd.DataFrame({k: m.predict_proba(df) for k, m in self.models.items()}, index=df.index)

    def predict_proba(self, df):
        return self.meta.predict_proba(self._Z(self.base_predictions(df).values, df.phase.values))[:, 1]
