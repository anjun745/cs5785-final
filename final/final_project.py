# %% [markdown]
# # CS5785 Final Project — Clinical-trial outcome prediction: HINT vs. Midterm vs. Final model
#
# This notebook produces every number, table and figure in the report.
#
# * `HINT_Final_Project.ipynb` — Part 1.2: pretrained HINT inference (Colab notebook, completed `to_hint_inputs`).
# * `embed.py` — sentence-encoder embeddings of criteria / diseases / drugs (cached in `cache/`).
# * `common.py` — data loading, the Midterm model (unchanged), metrics, prior-shift utilities.
# * `features.py` — structured features and the point-in-time historical-success encoder.
# * `models.py` — multi-view LR, LightGBM, and the PyTorch component network.
#
# Data: the Kaggle CSVs in `../data/part1/` (Part 1 and Part 2 outcome files are byte-identical).
# Runtime: ~25 min on a laptop CPU (Apple M2 Pro) after `python embed.py pubmedbert` (~6 min on MPS).

# %%
import warnings, time, json
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, log_loss, roc_auc_score

from common import *
from features import HistoryEncoder, structured
from models import TextLR, GBM, ComponentNet, DenseLR, TabLR, Stack, _logit

FIG, RES, SUB = Path("figures"), Path("results"), Path("submissions")
for d in (FIG, RES, SUB):
    d.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
COL = {"Midterm": "#4C72B0", "HINT": "#DD8452", "Final": "#55A868", "other": "#8C8C8C"}

tr, va, te = load()
pool = pd.concat([tr, va], ignore_index=True)
sr_val = pd.read_csv(DATA / "stopping_reason_val.csv")
macros = {}          # numbers exported to the LaTeX report

def M(name, value, fmt="{:.4f}"):
    macros[name] = fmt.format(value) if not isinstance(value, str) else value
    return value

print(tr.shape, va.shape, te.shape)

# %% [markdown]
# ## 0. Data overview
# The splits are *temporal*: train/val trials started 1993–2013 (random 9:1 split), test trials started 2014–2021.
# The success rate rises steeply with start year, so the test period differs from what validation measures.

# %%
summary = pd.concat({"train": tr.groupby("phase").label.agg(["size", "mean"]),
                     "val": va.groupby("phase").label.agg(["size", "mean"]),
                     "test": te.groupby("phase").start_year.agg(["size"])}, axis=1).round(3)
print(summary)
print("start year  train:", tr.start_year.min(), "-", tr.start_year.max(), "| test:", te.start_year.min(), "-", te.start_year.max())
for ph in PHASES:
    M(f"nTrain{ph}", int((tr.phase == ph).sum()), "{:,}"); M(f"rateTrain{ph}", tr.label[tr.phase == ph].mean(), "{:.2f}")
    M(f"nVal{ph}", int((va.phase == ph).sum()), "{:,}")

yr = pool.groupby("start_year").label.agg(["mean", "size"])
fig, ax = plt.subplots(1, 2, figsize=(8, 2.6))
ax[0].hist([pool.start_year.dropna(), te.start_year.dropna()], bins=np.arange(1992.5, 2022.5), stacked=True,
           label=["train+val", "test"], color=[COL["Midterm"], COL["HINT"]])
ax[0].set_xlabel("start year"); ax[0].set_ylabel("trials"); ax[0].legend(frameon=False)
for ph, ls in zip(PHASES, ["-", "--", ":"]):
    s = pool[pool.phase == ph].groupby("start_year").label.agg(["mean", "size"]).query("size >= 20")
    ax[1].plot(s.index, s["mean"], ls, label=f"Phase {ph}")
ax[1].set_xlabel("start year"); ax[1].set_ylabel("success rate"); ax[1].legend(frameon=False)
ax[1].set_title("success rate rises over time (years with ≥20 trials)")
plt.tight_layout(); plt.savefig(FIG / "data_years.pdf", bbox_inches="tight"); plt.show()

# %% [markdown]
# # Part 1 — Investigating HINT
#
# ## 1.1 HINT architecture (summary; details in the report)
# HINT (Fu et al., 2022) encodes **drug molecules** (MPNN over SMILES graphs), **diseases** (GRAM over the ICD-10
# hierarchy) and **eligibility criteria** (BioBERT sentence embeddings of inclusion/exclusion items), pretrains
# knowledge nodes on external data (five ADMET property predictors for the drug; a disease-risk encoder trained on
# historical trial success), connects all component embeddings in a hierarchical interaction graph (13 nodes) and
# runs a dynamic attentive GCN; the trial-prediction node is mapped to P(success). One model is trained per phase.
# The Midterm model is a linear model over sparse TF-IDF n-grams of the same text fields, shared across phases.
#
# ## 1.2 Pretrained HINT on the Kaggle test set
# Run `HINT_Final_Project.ipynb` (Colab or locally). It writes `hint_part1_submission.csv`, which we submitted to the
# Part 1 Kaggle competition. Below we load it and compare it with the Midterm model's test predictions.

# %%
hint = pd.read_csv(SUB / "part1_hint_submission.csv")
assert (hint.ID == te.ID).all()
midterm_full = PooledPhaseLR(1.0).fit(pool)                  # the Midterm model refit on train+val, as submitted
p_mid_test = np.clip(midterm_full.predict_proba(te), 0.02, 0.98)
te_pred = te[["ID", "phase"]].assign(HINT=hint.label.values, Midterm=p_mid_test)
print(te_pred.groupby("phase")[["HINT", "Midterm"]].agg(["mean", "std"]).round(3))
print("Spearman correlation HINT vs Midterm per phase:",
      {ph: round(te_pred[te_pred.phase == ph][["HINT", "Midterm"]].corr("spearman").iloc[0, 1], 3) for ph in PHASES})
for ph in PHASES:
    M(f"hintMean{ph}", te_pred.HINT[te_pred.phase == ph].mean(), "{:.2f}")
    M(f"midMean{ph}", te_pred.Midterm[te_pred.phase == ph].mean(), "{:.2f}")
    M(f"rhoHintMid{ph}", te_pred[te_pred.phase == ph][["HINT", "Midterm"]].corr("spearman").iloc[0, 1], "{:.2f}")
te_pred[["ID"]].assign(label=p_mid_test).to_csv(SUB / "midterm_model_test_predictions.csv", index=False)

# %% [markdown]
# **Kaggle scores (public leaderboard, log loss).** Filled in after submission — see `results/kaggle_scores.json`.

# %%
kaggle = json.load(open(RES / "kaggle_scores.json")) if (RES / "kaggle_scores.json").exists() else {}
print(kaggle)
for k, v in kaggle.items():
    M(f"kaggle{k}", v) if isinstance(v, (int, float)) else None

fig, ax = plt.subplots(1, 3, figsize=(9, 2.5), sharey=True)
for a, ph in zip(ax, PHASES):
    d = te_pred[te_pred.phase == ph]
    a.hist([d.Midterm, d.HINT], bins=np.linspace(0, 1, 21), label=["Midterm", "HINT"], color=[COL["Midterm"], COL["HINT"]])
    a.set_title(f"Phase {ph} test predictions"); a.set_xlabel("P(success)")
ax[0].set_ylabel("trials"); ax[0].legend(frameon=False)
plt.tight_layout(); plt.savefig(FIG / "test_pred_hist.pdf", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 1.3 Midterm model errors by stopping reason (validation)
# The Midterm model is fit on `outcome_train` only and scored on `outcome_val`. All 198 annotated trials are failures
# (label 0) that were *terminated early*; the remaining 254 failed validation trials ran to completion and missed
# their endpoint. A trial can belong to several categories, so category counts sum to more than 198.

# %%
p_mid_val = PooledPhaseLR(1.0).fit(tr).predict_proba(va)
val_pred = va[["ID", "phase", "label"]].assign(Midterm=p_mid_val)

def reason_table(pred_col, df=val_pred):
    m = sr_val.merge(df, on="ID")
    assert len(m) == len(sr_val) and (m.label == 0).all()
    rows = [{"category": r, "n": int(m[r].sum()), "n I": int(m[m[r] == 1].phase.eq("I").sum()),
             "n II": int(m[m[r] == 1].phase.eq("II").sum()), "n III": int(m[m[r] == 1].phase.eq("III").sum()),
             "frac pred. successful": (m.loc[m[r] == 1, pred_col] >= 0.5).mean(),
             "mean P(success)": m.loc[m[r] == 1, pred_col].mean()} for r in REASONS]
    f = df[df.label == 0]; ann = f.ID.isin(sr_val.ID)
    for name, s in [("All annotated (terminated)", f[ann]), ("Failed, completed (no reason)", f[~ann]),
                    ("All failed trials", f)]:
        rows.append({"category": name, "n": len(s), "n I": int((s.phase == "I").sum()), "n II": int((s.phase == "II").sum()),
                     "n III": int((s.phase == "III").sum()), "frac pred. successful": (s[pred_col] >= 0.5).mean(),
                     "mean P(success)": s[pred_col].mean()})
    return pd.DataFrame(rows).set_index("category")

reason_mid = reason_table("Midterm")
print(reason_mid.round(3))
for r in REASONS:
    M(f"n{r}", int(reason_mid.loc[r, "n"]), "{:d}"); M(f"fp{r}", reason_mid.loc[r, "frac pred. successful"], "{:.2f}")
M("fpAnnotated", reason_mid.loc["All annotated (terminated)", "frac pred. successful"], "{:.2f}")
M("fpCompleted", reason_mid.loc["Failed, completed (no reason)", "frac pred. successful"], "{:.2f}")
M("fpAllFailed", reason_mid.loc["All failed trials", "frac pred. successful"], "{:.2f}")

# %% [markdown]
# Is the Efficacy/Other gap just a phase effect? Phase III has a 65% base rate, so the model leans towards "success" there.
# We check by comparing each category's false-positive rate with the false-positive rate of *all* failed trials of the
# same phase mix (expected FP rate), and by looking at single-reason trials only.

# %%
m = sr_val.merge(val_pred, on="ID")
fp_phase = val_pred[val_pred.label == 0].groupby("phase").Midterm.apply(lambda s: (s >= 0.5).mean())
rows = []
for r in REASONS:
    s = m[m[r] == 1]
    single = m[(m[r] == 1) & (m[REASONS].sum(1) == 1)]
    rows.append({"category": r, "observed FP": (s.Midterm >= 0.5).mean(),
                 "expected FP from phase mix": s.phase.map(fp_phase).mean(),
                 "single-reason n": len(single), "single-reason FP": (single.Midterm >= 0.5).mean()})
phase_adj = pd.DataFrame(rows).set_index("category").round(3)
print("FP rate of failed val trials by phase:", fp_phase.round(3).to_dict())
print(phase_adj)

# %% [markdown]
# ## 1.4 Beyond log loss: discrimination, calibration and decision value (Midterm model, validation)
# * **Discrimination** — ROC-AUC and PR-AUC with bootstrap 95% CIs (ranking quality, insensitive to calibration).
# * **Calibration** — reliability diagram, expected calibration error (ECE), Brier score and its Murphy decomposition
#   (Brier = reliability − resolution + uncertainty).
# * **Decision value** — a sponsor with a limited budget funds only the top-k% of trials ranked by the model:
#   success rate (precision@k) among those versus the base rate (lift), and the *failed-trial recall* at a fixed
#   false-alarm budget.
# * **Log-loss skill score** — 1 − LL/LL(prior), the fraction of the base-rate log loss the model removes.

# %%
def brier_decomp(y, p, n_bins=10):
    y, p = np.asarray(y), np.asarray(p); b = np.minimum((p * n_bins).astype(int), n_bins - 1); ybar = y.mean()
    rel = sum((b == k).mean() * (p[b == k].mean() - y[b == k].mean()) ** 2 for k in range(n_bins) if (b == k).any())
    res = sum((b == k).mean() * (y[b == k].mean() - ybar) ** 2 for k in range(n_bins) if (b == k).any())
    return rel, res, ybar * (1 - ybar)

def precision_at(y, p, frac):
    k = max(1, int(round(frac * len(y)))); return np.asarray(y)[np.argsort(-np.asarray(p))[:k]].mean()

def alt_metrics(df, p, prior_by_phase):
    rows = {}
    for ph in PHASES + ["all"]:
        msk = (df.phase == ph).values if ph != "all" else np.ones(len(df), bool)
        y, q = df.label.values[msk], np.asarray(p)[msk]
        pri = np.array([prior_by_phase[x] for x in df.phase.values[msk]])
        rel, res, unc = brier_decomp(y, q)
        auc_ci = bootstrap_ci(y, q, roc_auc_score, n=1000)
        fpr, tpr, thr = roc_curve(1 - y, 1 - q)          # "positive" = failure
        rows[ph] = {"Log Loss": log_loss(y, q), "LL skill vs prior": 1 - log_loss(y, q) / log_loss(y, pri),
                    "ROC-AUC": roc_auc_score(y, q), "AUC 95% CI": f"[{auc_ci[0]:.3f}, {auc_ci[1]:.3f}]",
                    "PR-AUC": metrics(y, q)["PR-AUC"], "Brier": metrics(y, q)["Brier"], "reliability": rel,
                    "resolution": res, "ECE": ece(y, q), "base rate": y.mean(),
                    "prec@top20%": precision_at(y, q, 0.2), "lift@top20%": precision_at(y, q, 0.2) / y.mean(),
                    "fail-recall@FPR10%": np.interp(0.10, fpr, tpr)}
    return pd.DataFrame(rows).T

prior_tr = tr.groupby("phase").label.mean().to_dict()
alt_mid = alt_metrics(va, p_mid_val, prior_tr)
print(alt_mid.to_string())
for ph in PHASES + ["all"]:
    k = ph if ph != "all" else "All"
    M(f"midAUC{k}", alt_mid.loc[ph, "ROC-AUC"], "{:.3f}"); M(f"midAUCci{k}", alt_mid.loc[ph, "AUC 95% CI"])
    M(f"midECE{k}", alt_mid.loc[ph, "ECE"], "{:.3f}"); M(f"midSkill{k}", alt_mid.loc[ph, "LL skill vs prior"], "{:.3f}")
    M(f"midPrecTop{k}", alt_mid.loc[ph, "prec@top20%"], "{:.2f}"); M(f"midLift{k}", alt_mid.loc[ph, "lift@top20%"], "{:.2f}")
    M(f"midFailRec{k}", alt_mid.loc[ph, "fail-recall@FPR10%"], "{:.2f}"); M(f"midBrier{k}", alt_mid.loc[ph, "Brier"], "{:.3f}")
    M(f"midRel{k}", alt_mid.loc[ph, "reliability"], "{:.4f}"); M(f"midRes{k}", alt_mid.loc[ph, "resolution"], "{:.4f}")

# %%
# reliability diagrams (Midterm, validation)
def reliability(ax, y, p, label, color, n_bins=10):
    b = np.minimum((np.asarray(p) * n_bins).astype(int), n_bins - 1)
    xs = [np.asarray(p)[b == k].mean() for k in range(n_bins) if (b == k).sum() >= 5]
    ys = [np.asarray(y)[b == k].mean() for k in range(n_bins) if (b == k).sum() >= 5]
    ax.plot(xs, ys, "o-", ms=3, label=label, color=color)
    ax.plot([0, 1], [0, 1], ":", color="gray", lw=0.8)

# %% [markdown]
# # Part 2 — Improving clinical-trial outcome prediction
#
# ## 2.1 Evaluation protocols
# * **(V) validation** — fit on train, score val (prescribed for model selection).
# * **(T) temporal holdout** — fit on train∪val trials that started ≤ 2009, score trials that started 2010–2013.
# * **(S) similarity-reweighted validation** — validation re-weighted so its nearest-neighbour similarity to the
#   training set matches the test set (importance weighting; uses only test *features*).
#
# The metric is the phase-mean log loss (Kaggle weights the three phases equally: 500 trials each).

# %%
early = pool[pool.start_year <= 2009].reset_index(drop=True)
late = pool[pool.start_year >= 2010].reset_index(drop=True)
M("nEarly", len(early), "{:,}"); M("nLate", len(late), "{:,}")
print("temporal split:", len(early), "->", len(late), "| success rate", round(early.label.mean(), 3), "->", round(late.label.mean(), 3))

feat_tr = FieldFeaturizer().fit(tr)
sim_val, sim_test = nn_similarity(tr, va, feat_tr), nn_similarity(tr, te, feat_tr)
w_sim = similarity_weights(sim_val, sim_test)
M("essS", (w_sim.sum() ** 2 / (w_sim ** 2).sum()), "{:.0f}")
M("simFracValHigh", f"{100 * (sim_val > 0.9).mean():.1f}\\%"); M("simFracTestHigh", f"{100 * (sim_test > 0.9).mean():.1f}\\%")
M("simMedVal", np.median(sim_val), "{:.2f}"); M("simMedTest", np.median(sim_test), "{:.2f}")
print("median NN similarity val/test:", np.median(sim_val).round(3), np.median(sim_test).round(3))

# %%
CACHE = Path("cache"); CACHE.mkdir(exist_ok=True)
import pickle

def cached(key, fn):
    f = CACHE / f"exp_{key}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    out = fn(); pickle.dump(out, open(f, "wb")); return out

results, PRED, MAKERS = [], {}, {}

def evaluate(name, make, group, temporal=True):
    """Fit on train -> val, and (optionally) on early -> late. Cached on disk by name."""
    def run():
        t = time.time(); out = {"val": make().fit(tr).predict_proba(va)}
        if temporal:
            out["temp"] = make().fit(early).predict_proba(late)
        out["sec"] = time.time() - t
        return out
    out = cached(name.replace(" ", "_").replace("/", "-"), run)
    PRED[name], MAKERS[name] = out, make
    rv = phase_metrics(va, out["val"])
    row = {"group": group, "model": name, "V LL": rv.loc["mean", "Log Loss"], "V AUC": rv.loc["mean", "ROC-AUC"],
           "S LL": weighted_phase_ll(va, out["val"], w_sim),
           **{f"V LL {ph}": rv.loc[ph, "Log Loss"] for ph in PHASES}}
    if "temp" in out:
        rt = phase_metrics(late, out["temp"])
        row.update({"T LL": rt.loc["mean", "Log Loss"], "T AUC": rt.loc["mean", "ROC-AUC"]})
    results.append(row)
    print(f"{name:48s} V={row['V LL']:.4f} (AUC {row['V AUC']:.3f})  S={row['S LL']:.4f}"
          + (f"  T={row['T LL']:.4f} (AUC {row['T AUC']:.3f})" if "T LL" in row else "") + f"  [{out['sec']:.0f}s]")
    return out

# %% [markdown]
# ## 2.2 Single-view base learners and ablations
# Each new information source is first tested in isolation (one learner per view), then inside the learners
# that can combine views. The two history encodings are compared directly:
# *oof* (5-fold out-of-fold target encoding over all training trials) versus *point-in-time* (pit: each trial
# only sees trials that started in earlier years — what is available for a 2014+ test trial).

# %%
evaluate("Midterm: TF-IDF phase-augmented LR", lambda: TextLR(1.0), "Midterm")
for C in [0.3, 3.0]:
    evaluate(f"TF-IDF LR C={C}", lambda C=C: TextLR(C), "text")
for C in [0.0001, 0.0003, 0.001, 0.003]:
    evaluate(f"PubMedBERT LR C={C}", lambda C=C: DenseLR(C), "dense")
evaluate("MiniLM LR C=0.003", lambda: DenseLR(0.003, "minilm"), "dense")
evaluate("Structured only LR", lambda: TabLR(0.03, use_history=False), "tab")
for C in [0.003, 0.01, 0.03, 0.1]:
    evaluate(f"Structured+history(pit) LR C={C}", lambda C=C: TabLR(C), "tab")
evaluate("Structured+history(oof) LR C=0.03", lambda: TabLR(0.03, "oof"), "tab")

# %%
evaluate("LightGBM tab(pit)", lambda: GBM(n_pca=0, stack_text=False), "gbm")
evaluate("LightGBM tab(pit)+PCA16 emb", lambda: GBM(stack_text=False), "gbm")
evaluate("LightGBM tab(oof)+PCA16 emb", lambda: GBM(stack_text=False, history_mode="oof"), "gbm")
evaluate("LightGBM tab(pit)+PCA16 emb+TF-IDF-LR score", lambda: GBM(), "gbm")
for leaves in [7, 31]:
    evaluate(f"LightGBM tab(pit)+PCA16 emb leaves={leaves}",
             lambda l=leaves: GBM(stack_text=False, params={"num_leaves": l, "min_child_samples": 40 if l < 20 else 20}), "gbm")

# %%
evaluate("ComponentNet tab(pit) only", lambda: ComponentNet(use_text=False, h=32, drop=0.5), "net")
evaluate("ComponentNet emb, no history", lambda: ComponentNet(use_history=False, h=32, drop=0.5), "net")
evaluate("ComponentNet emb+tab(oof)", lambda: ComponentNet(history_mode="oof", h=32, drop=0.5), "net")
for h, hid, drop in [(16, 64, 0.5), (32, 128, 0.5), (64, 128, 0.3), (128, 256, 0.3)]:
    evaluate(f"ComponentNet emb+tab(pit) h={h} hid={hid} drop={drop}",
             lambda h=h, hid=hid, drop=drop: ComponentNet(h=h, hid=hid, drop=drop), "net")
evaluate("ComponentNet MiniLM emb+tab(pit) h=32", lambda: ComponentNet(emb="minilm", h=32, drop=0.5), "net")

# %% [markdown]
# ## 2.3 Stacking the views
# Five base learners, one meta-learner (phase-augmented LR on base-model logits). The meta-learner is trained either
# on random 5-fold out-of-fold predictions or on **forward-chaining** predictions (each block of start years predicted
# by base models trained on strictly earlier years). Base predictions are stored so that ablations only refit the
# meta-learner.

# %%
from models import Stack, DenseLR, TabLR, _logit
from sklearn.linear_model import LogisticRegression

BASES = {"text": lambda: TextLR(1.0), "dense": lambda: DenseLR(0.001), "tab": lambda: TabLR(0.03),
         "gbm": lambda: GBM(n_pca=16, stack_text=False), "net": lambda: ComponentNet(n_seeds=3)}
BASE_LABEL = {"text": "TF-IDF LR (Midterm)", "dense": "PubMedBERT LR", "tab": "Struct+history LR",
              "gbm": "LightGBM", "net": "ComponentNet"}

def run_stack(cv):
    out = {}
    for name, A, B in [("val", tr, va), ("temporal", early, late)]:
        s = Stack(BASES, cv=cv).fit(A)
        out[name] = {"oof": s.oof, "trainA": A[["ID", "phase", "label", "start_year"]], "base_B": s.base_predictions(B),
                     "stack_B": s.predict_proba(B), "B": B[["ID", "phase", "label", "start_year"]], "coef": s.meta.coef_}
    return out

STK = {}
for cv in ["random", "forward"]:
    f = CACHE / f"stack_{cv}.pkl"
    STK[cv] = pickle.load(open(f, "rb")) if f.exists() else run_stack(cv)
    if not f.exists():
        pickle.dump(STK[cv], open(f, "wb"))

def meta_fit_predict(d, cols):
    """refit the meta-learner on stored OOF predictions using a subset of base models"""
    oof, A = d["oof"], d["trainA"]; have = oof[cols].notna().all(1).values
    Z = phase_augment(_logit(oof.loc[have, cols].values), A.phase.values[have])
    meta = LogisticRegression(C=1.0, max_iter=3000).fit(Z, A.label.values[have])
    return meta.predict_proba(phase_augment(_logit(d["base_B"][cols].values), d["B"].phase.values))[:, 1]

def score(pv, pt):
    rv, rt = phase_metrics(va, pv), phase_metrics(late, pt)
    return {"V LL": rv.loc["mean", "Log Loss"], "V AUC": rv.loc["mean", "ROC-AUC"], "S LL": weighted_phase_ll(va, pv, w_sim),
            "T LL": rt.loc["mean", "Log Loss"], "T AUC": rt.loc["mean", "ROC-AUC"],
            **{f"V LL {ph}": rv.loc[ph, "Log Loss"] for ph in PHASES}}

allb = list(BASES)
stack_rows = []
for cv in ["random", "forward"]:
    S = STK[cv]
    stack_rows.append({"group": "stack", "model": f"Stack ({cv} folds), all 5 views",
                       **score(S["val"]["stack_B"], S["temporal"]["stack_B"])})
    for drop in allb:
        cols = [c for c in allb if c != drop]
        stack_rows.append({"group": f"ablation-{cv}", "model": f"Stack ({cv}) without {BASE_LABEL[drop]}",
                           **score(meta_fit_predict(S["val"], cols), meta_fit_predict(S["temporal"], cols))})
avg = lambda d, cols: 1 / (1 + np.exp(-_logit(d["base_B"][cols].values).mean(1)))
stack_rows.append({"group": "stack", "model": "Equal-weight logit average of 5 views",
                   **score(avg(STK["forward"]["val"], allb), avg(STK["forward"]["temporal"], allb))})
stack_tab = pd.DataFrame(stack_rows)
print(stack_tab[["model", "V LL", "S LL", "T LL", "V AUC", "T AUC"]].round(4).to_string(index=False))

# %%
# what did the meta-learner learn?  shared + phase-specific coefficients -> effective weight per phase
for cv in ["random", "forward"]:
    c = STK[cv]["val"]["coef"].ravel(); k = len(allb)
    W = pd.DataFrame({ph: c[:k] + c[k * (i + 1):k * (i + 2)] for i, ph in enumerate(PHASES)}, index=[BASE_LABEL[b] for b in allb])
    print(f"meta-learner weights ({cv} folds; logit units):"); print(W.round(2))
W_forward = W

# %% [markdown]
# ## 2.4 Does the rising base rate need a prior correction?
# Test trials start after 2014, when success rates are higher. We check on the temporal holdout whether correcting
# the Midterm model's probabilities for a new class prior helps: (a) EM prior estimation on the unlabeled target set
# (Saerens et al., 2002), (b) extrapolating each phase's start-year trend from training labels, and (c) an oracle
# that plugs in the true holdout base rate (upper bound; uses target labels, reference only).

# %%
q = PRED["Midterm: TF-IDF phase-augmented LR"]["temp"]
pi_e = early.groupby("phase").label.mean().to_dict()
shift_rows = [{"correction": "none", "T LL": phase_metrics(late, q).loc["mean", "Log Loss"]}]
qa, est = adapt_by_phase(late, q, pi_e)
shift_rows.append({"correction": "EM prior (Saerens)", "T LL": phase_metrics(late, qa).loc["mean", "Log Loss"],
                   "estimated prior": {k: round(v, 3) for k, v in est.items()}})
qy, qo = q.copy(), q.copy()
for ph in PHASES:
    e = early[early.phase == ph]; mk = (late.phase == ph).values
    trend = LogisticRegression(C=1).fit(e[["start_year"]].fillna(2007) - 2007, e.label)
    qy[mk] = prior_shift(q[mk], pi_e[ph], trend.predict_proba(late[mk][["start_year"]].fillna(2007) - 2007)[:, 1])
    qo[mk] = prior_shift(q[mk], pi_e[ph], late.label[mk].mean())
shift_rows.append({"correction": "year-trend prior", "T LL": phase_metrics(late, qy).loc["mean", "Log Loss"]})
shift_rows.append({"correction": "oracle prior (uses labels)", "T LL": phase_metrics(late, qo).loc["mean", "Log Loss"]})
shift_tab = pd.DataFrame(shift_rows)
print(shift_tab.to_string(index=False))
print("mean prediction on holdout vs true rate:", pd.Series(q).groupby(late.phase.values).mean().round(3).to_dict(),
      late.groupby("phase").label.mean().round(3).to_dict())
M("shiftNone", shift_rows[0]["T LL"]); M("shiftEM", shift_rows[1]["T LL"], "{:.2f}"); M("shiftTrend", shift_rows[2]["T LL"])
M("shiftOracle", shift_rows[3]["T LL"])
for ph in PHASES:
    M(f"lateRate{ph}", late.label[late.phase == ph].mean(), "{:.2f}"); M(f"earlyRate{ph}", pi_e[ph], "{:.2f}")
    M(f"lateMeanPred{ph}", q[(late.phase == ph).values].mean(), "{:.2f}")

# %% [markdown]
# ## 2.5 Results table, model selection and the final fit

# %%
res = pd.concat([pd.DataFrame(results), stack_tab], ignore_index=True)
res.to_csv(RES / "all_results.csv", index=False)
show = ["group", "model", "V LL", "S LL", "T LL", "V AUC", "T AUC"]
print(res[show].round(4).to_string(index=False))

# %% [markdown]
# ### Final model: equal-weight logit average of the five views
# The forward-chained stack beats every single model on (T), but its learned weights move around between phases
# and folds; an *equal-weight* average of the five base-model logits is at least as good on every test-like
# criterion and has nothing to fit, so it is the most robust choice under drift (the "forecast-combination puzzle").
# Each base model uses the configuration selected in 2.2.

# %%
# Hyper-parameters of every base learner are chosen by ONE rule: the configuration (within the learner's family,
# using only its own views) with the lowest mean of the (V) and (T) log losses.
FAMILIES = {
    "text": ["Midterm: TF-IDF phase-augmented LR", "TF-IDF LR C=0.3", "TF-IDF LR C=3.0"],
    "dense": [m for m in MAKERS if m.startswith(("PubMedBERT LR", "MiniLM LR"))],
    "tab": [m for m in MAKERS if m.startswith("Structured")],
    "gbm": [m for m in MAKERS if m.startswith("LightGBM") and "TF-IDF" not in m],   # no text view inside GBM
    "net": [m for m in MAKERS if m.startswith("ComponentNet")]}
rr = pd.DataFrame(results).set_index("model")
sel_rows = []
for fam, cands in FAMILIES.items():
    crit = (rr.loc[cands, "V LL"] + rr.loc[cands, "T LL"]) / 2
    for c in cands:
        sel_rows.append({"family": fam, "config": c, "V LL": rr.loc[c, "V LL"], "T LL": rr.loc[c, "T LL"],
                         "(V+T)/2": crit[c], "selected": c == crit.idxmin()})
selection = pd.DataFrame(sel_rows)
print(selection.round(4).to_string(index=False))
FINAL_BASES = {fam: (name, MAKERS[name]) for fam, name in
               selection[selection.selected].set_index("family")["config"].items()}
print("selected:", {k: v[0] for k, v in FINAL_BASES.items()})
SEL = {k: v[0] for k, v in FINAL_BASES.items()}
lavg = lambda ps: 1 / (1 + np.exp(-np.mean([_logit(np.asarray(p)) for p in ps], axis=0)))
ens = lambda keys, split: lavg([PRED[FINAL_BASES[k][0]][split] for k in keys])
fb = list(FINAL_BASES)
p_final_val, p_final_temp = ens(fb, "val"), ens(fb, "temp")
final_row = {"group": "final", "model": "FINAL: equal-weight average of 5 views", **score(p_final_val, p_final_temp)}
abl_rows = [final_row]
for drop in fb:
    keys = [k for k in fb if k != drop]
    abl_rows.append({"group": "ablation-final", "model": f"final without {BASE_LABEL[drop]}",
                     **score(ens(keys, "val"), ens(keys, "temp"))})
for keys, nm in [(["text", "net"], "TF-IDF LR + ComponentNet"), (["text", "gbm"], "TF-IDF LR + LightGBM"),
                 (["text", "dense"], "TF-IDF LR + PubMedBERT LR")]:
    abl_rows.append({"group": "ablation-final", "model": f"average of {nm}", **score(ens(keys, "val"), ens(keys, "temp"))})
abl_tab = pd.DataFrame(abl_rows)
print(abl_tab[["model", "V LL", "S LL", "T LL", "V AUC", "T AUC"]].round(4).to_string(index=False))

# paired bootstrap of the improvement over the Midterm model
def paired_boot(df, p_ref, p_new, n=2000, seed=SEED):
    rng = np.random.default_rng(seed); y, ph = df.label.values, df.phase.values
    def pll(i, p):
        return np.mean([log_loss(y[i][ph[i] == q], np.clip(p[i][ph[i] == q], 1e-6, 1 - 1e-6), labels=[0, 1]) for q in PHASES])
    full = pll(np.arange(len(y)), p_ref) - pll(np.arange(len(y)), p_new)
    d = np.array([pll(i, p_ref) - pll(i, p_new) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))])
    return full, np.quantile(d, [0.025, 0.975]), (d > 0).mean()

p_mid_temp = PRED["Midterm: TF-IDF phase-augmented LR"]["temp"]
bT = paired_boot(late, p_mid_temp, p_final_temp); bV = paired_boot(va, p_mid_val, p_final_val)
print("Final vs Midterm, temporal: gain %.4f  95%% CI [%.4f, %.4f]  P(gain>0)=%.3f" % (bT[0], *bT[1], bT[2]))
print("Final vs Midterm, validation: gain %.4f  95%% CI [%.4f, %.4f]  P(gain>0)=%.3f" % (bV[0], *bV[1], bV[2]))
M("gainT", bT[0]); M("gainTlo", bT[1][0]); M("gainThi", bT[1][1]); M("gainV", bV[0]); M("gainVlo", bV[1][0]); M("gainVhi", bV[1][1])
bS = paired_boot(late, p_mid_temp, STK["forward"]["temporal"]["stack_B"])
M("gainStackT", bS[0]); M("gainStackTlo", bS[1][0]); M("gainStackThi", bS[1][1])

# %% [markdown]
# ### Refit on train ∪ val and predict the test set (Kaggle Part 2)

# %%
def fit_final_test():
    return {k: make().fit(pool).predict_proba(te) for k, (_, make) in FINAL_BASES.items()}
import hashlib
sel_key = hashlib.md5("|".join(SEL[k] for k in fb).encode()).hexdigest()[:8]
test_base = cached(f"final_test_base_predictions_{sel_key}", fit_final_test)
p_final_test = np.clip(lavg(list(test_base.values())), 0.02, 0.98)
sub = te[["ID"]].assign(label=p_final_test)
assert len(sub) == 1500 and sub.ID.is_unique and sub.label.between(0, 1).all()
assert (sub.ID == pd.read_csv(DATA / "sample_submission.csv").ID).all()
sub.to_csv(SUB / "part2_final_submission.csv", index=False)
te_pred["Final"] = p_final_test
print(te_pred.groupby("phase")[["HINT", "Midterm", "Final"]].mean().round(3))
print("Spearman with HINT:", {ph: round(te_pred[te_pred.phase == ph][["HINT", "Final"]].corr("spearman").iloc[0, 1], 3) for ph in PHASES})
for ph in PHASES:
    M(f"finMean{ph}", te_pred.Final[te_pred.phase == ph].mean(), "{:.2f}")
    M(f"rhoHintFin{ph}", te_pred[te_pred.phase == ph][["HINT", "Final"]].corr("spearman").iloc[0, 1], "{:.2f}")
    M(f"rhoMidFin{ph}", te_pred[te_pred.phase == ph][["Midterm", "Final"]].corr("spearman").iloc[0, 1], "{:.2f}")

# %% [markdown]
# ## 2.6 Final vs Midterm: stopping reasons and metrics beyond log loss (validation)

# %%
val_pred["Final"] = p_final_val
reason_fin = reason_table("Final")
reason_cmp = pd.DataFrame({"n": reason_mid["n"], "Midterm FP": reason_mid["frac pred. successful"],
                           "Final FP": reason_fin["frac pred. successful"],
                           "Midterm mean p": reason_mid["mean P(success)"], "Final mean p": reason_fin["mean P(success)"]})
print(reason_cmp.round(3))
for r in REASONS:
    M(f"fpFin{r}", reason_fin.loc[r, "frac pred. successful"], "{:.2f}")
M("fpFinAnnotated", reason_fin.loc["All annotated (terminated)", "frac pred. successful"], "{:.2f}")
M("fpFinCompleted", reason_fin.loc["Failed, completed (no reason)", "frac pred. successful"], "{:.2f}")
M("fpFinAllFailed", reason_fin.loc["All failed trials", "frac pred. successful"], "{:.2f}")
alt_fin = alt_metrics(va, p_final_val, prior_tr)
alt_fin_T = alt_metrics(late, p_final_temp, pi_e); alt_mid_T = alt_metrics(late, p_mid_temp, pi_e)
print(pd.concat({"Midterm V": alt_mid.loc["all"], "Final V": alt_fin.loc["all"],
                 "Midterm T": alt_mid_T.loc["all"], "Final T": alt_fin_T.loc["all"]}, axis=1).to_string())
for nm, tab_ in [("finV", alt_fin), ("midT", alt_mid_T), ("finT", alt_fin_T)]:
    M(f"{nm}AUC", tab_.loc["all", "ROC-AUC"], "{:.3f}"); M(f"{nm}ECE", tab_.loc["all", "ECE"], "{:.3f}")
    M(f"{nm}Prec", tab_.loc["all", "prec@top20%"], "{:.2f}"); M(f"{nm}FailRec", tab_.loc["all", "fail-recall@FPR10%"], "{:.2f}")
    M(f"{nm}Brier", tab_.loc["all", "Brier"], "{:.3f}"); M(f"{nm}Skill", tab_.loc["all", "LL skill vs prior"], "{:.3f}")
M("midTPrecBase", alt_mid_T.loc["all", "base rate"], "{:.2f}")

# %% [markdown]
# ## Figures for the report

# %%
# Fig. 1: why validation is optimistic -- success rate drift, train-similarity of val vs test, LL by similarity
fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.5))
for ph, ls in zip(PHASES, ["-", "--", ":"]):
    s = pool[pool.phase == ph].groupby("start_year").label.agg(["mean", "size"]).query("size >= 20")
    ax[0].plot(s.index, s["mean"], ls, label=f"Phase {ph}", color="k" if ph == "II" else None)
ax[0].axvspan(2013.5, 2016.5, color=COL["HINT"], alpha=0.15, label="test era")
ax[0].set_xlabel("start year"); ax[0].set_ylabel("success rate"); ax[0].legend(frameon=False, fontsize=7)
ax[0].set_title("(a) base rate drifts upward")
bins = np.linspace(0, 1, 41)
ax[1].hist(sim_val, bins, density=True, alpha=0.6, label="validation", color=COL["Midterm"])
ax[1].hist(sim_test, bins, density=True, alpha=0.6, label="test", color=COL["HINT"])
ax[1].set_xlabel("cosine sim. to nearest training trial"); ax[1].set_ylabel("density"); ax[1].legend(frameon=False)
ax[1].set_title("(b) test trials are farther from train")
qv = pd.qcut(sim_val, 4, labels=False)
for nm, p, c in [("Midterm", p_mid_val, COL["Midterm"]), ("Final", p_final_val, COL["Final"])]:
    ll = [np.mean([log_loss(va.label[(qv == k) & (va.phase == ph)], p[(qv == k) & (va.phase == ph).values], labels=[0, 1])
                   for ph in PHASES]) for k in range(4)]
    ax[2].plot(range(4), ll, "o-", label=nm, color=c)
share = [(sim_test <= np.quantile(sim_val, q)).mean() for q in [0.25, 0.5, 0.75, 1.0]]
share = np.diff([0] + share)
for k in range(4):
    ax[2].text(k, 0.43, f"{100 * share[k]:.0f}%\nof test", ha="center", fontsize=6.5, color=COL["HINT"])
ax[2].set_xticks(range(4)); ax[2].set_xticklabels(["Q1\nfar", "Q2", "Q3", "Q4\nnear-dup"])
ax[2].set_ylabel("val log loss"); ax[2].set_xlabel("quartile of similarity to train"); ax[2].legend(frameon=False)
ax[2].set_title("(c) text model wins on near-duplicates"); ax[2].set_ylim(0.4, 0.72)
plt.tight_layout(); plt.savefig(FIG / "fig_shift.pdf", bbox_inches="tight"); plt.show()
for k, lab in enumerate(["Qa", "Qb", "Qc", "Qd"]):
    M(f"testShare{lab}", f"{100 * share[k]:.0f}\\%")
    M(f"midLLsim{lab}", np.mean([log_loss(va.label[(qv == k) & (va.phase == ph)], p_mid_val[(qv == k) & (va.phase == ph).values], labels=[0, 1]) for ph in PHASES]), "{:.2f}")
    M(f"finLLsim{lab}", np.mean([log_loss(va.label[(qv == k) & (va.phase == ph)], p_final_val[(qv == k) & (va.phase == ph).values], labels=[0, 1]) for ph in PHASES]), "{:.2f}")

# %%
# Fig. 2: V vs T for every model (the validation/test-like trade-off) + hyper-parameter curves
allres = pd.concat([pd.DataFrame(results), stack_tab[stack_tab.group == "stack"], abl_tab[abl_tab.group == "final"]], ignore_index=True)
fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.8), gridspec_kw={"width_ratios": [1.5, 1, 1]})
gcol = {"Midterm": COL["Midterm"], "text": "#9ecae1", "dense": "#8172B3", "tab": "#937860", "gbm": "#DA8BC3",
        "net": "#CCB974", "stack": "#C44E52", "final": COL["Final"]}
for g, d in allres.dropna(subset=["T LL"]).groupby("group"):
    ax[0].scatter(d["V LL"], d["T LL"], s=40 if g in ("final", "Midterm", "stack") else 16, label=g, color=gcol.get(g, "gray"),
                  marker="*" if g == "final" else "o", zorder=3)
ax[0].set_xlabel("(V) validation log loss"); ax[0].set_ylabel("(T) temporal-holdout log loss")
ax[0].legend(frameon=False, fontsize=6.5, ncol=2); ax[0].set_title("every model: in-period vs forward-in-time")
ax[0].set_xlim(0.56, 0.66); ax[0].set_ylim(0.545, 0.64)
r = pd.DataFrame(results)
hp = r[r.model.str.startswith("ComponentNet emb+tab(pit) h=")].copy()
hp["h"] = hp.model.str.extract(r"h=(\d+)").astype(int)
hp = hp.sort_values("h")
ax[1].plot(hp.h, hp["V LL"], "o-", label="(V)"); ax[1].plot(hp.h, hp["T LL"], "s--", label="(T)")
ax[1].set_xscale("log", base=2); ax[1].set_xlabel("ComponentNet width h"); ax[1].set_ylabel("log loss")
ax[1].legend(frameon=False); ax[1].set_title("network capacity")
for prefix, lab in [("PubMedBERT LR C=", "PubMedBERT LR"), ("Structured+history(pit) LR C=", "Struct+hist LR"), ("TF-IDF LR C=", "TF-IDF LR")]:
    d = r[r.model.str.startswith(prefix)].copy()
    if prefix == "TF-IDF LR C=":
        d = pd.concat([d, r[r.model.str.startswith("Midterm")].assign(model="TF-IDF LR C=1.0")])
    d["C"] = d.model.str.extract(r"C=([0-9.]+)").astype(float); d = d.sort_values("C")
    ax[2].plot(d.C, d["T LL"], "o-", label=lab)
ax[2].set_xscale("log"); ax[2].set_xlabel("inverse regularisation C"); ax[2].set_ylabel("(T) log loss")
ax[2].legend(frameon=False, fontsize=7); ax[2].set_title("regularisation")
plt.tight_layout(); plt.savefig(FIG / "fig_models.pdf", bbox_inches="tight"); plt.show()

# %%
# Fig. 3: stopping reasons + reliability (Midterm vs Final)
fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.6), gridspec_kw={"width_ratios": [1.6, 1, 1]})
cats = REASONS + ["Failed, completed (no reason)"]
x = np.arange(len(cats))
ax[0].bar(x - 0.2, reason_mid.loc[cats, "frac pred. successful"], 0.4, label="Midterm", color=COL["Midterm"])
ax[0].bar(x + 0.2, reason_fin.loc[cats, "frac pred. successful"], 0.4, label="Final", color=COL["Final"])
for i, c in enumerate(cats):
    ax[0].text(i, 0.72, f"n={int(reason_mid.loc[c, 'n'])}", ha="center", fontsize=7)
ax[0].set_xticks(x); ax[0].set_xticklabels(["Safety", "Funding", "Efficacy", "Recruit.", "Other", "Completed\n(no reason)"], fontsize=7.5)
ax[0].set_ylabel("failed trials predicted\nsuccessful (p ≥ 0.5)"); ax[0].set_ylim(0, 0.8); ax[0].legend(frameon=False, fontsize=7, loc="upper left")
ax[0].set_title("(a) false positives by stopping reason (val)")
for a, (df_, pm, pf, t) in zip(ax[1:], [(va, p_mid_val, p_final_val, "(b) reliability, validation"),
                                        (late, p_mid_temp, p_final_temp, "(c) reliability, temporal holdout")]):
    reliability(a, df_.label, pm, "Midterm", COL["Midterm"]); reliability(a, df_.label, pf, "Final", COL["Final"])
    a.set_xlabel("predicted P(success)"); a.set_ylabel("observed success rate"); a.set_title(t); a.legend(frameon=False, fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "fig_errors.pdf", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## Export numbers and LaTeX tables for the report

# %%
def row_of(name, tab=None):
    tab = allres if tab is None else tab
    return tab[tab.model == name].iloc[0]

key_models = [("Midterm: TF-IDF phase-augmented LR", "Midterm: TF-IDF LR (view 1)"),
              (SEL["dense"], "PubMedBERT LR (view 2)"),
              ("Structured only LR", "Structured LR (view 3)"),
              ("Structured+history(oof) LR C=0.03", "Struct.+history LR, history out-of-fold"),
              ("Structured+history(pit) LR C=0.03", "Struct.+history LR, history point-in-time"),
              ("LightGBM tab(oof)+PCA16 emb", "LightGBM, history out-of-fold"),
              ("LightGBM tab(pit)+PCA16 emb", "LightGBM, history point-in-time"),
              ("ComponentNet emb, no history", "ComponentNet, no history"),
              ("ComponentNet emb+tab(oof)", "ComponentNet, history out-of-fold"),
              ("ComponentNet emb+tab(pit) h=32 hid=128 drop=0.5", "ComponentNet, history point-in-time"),
              ("Stack (random folds), all 5 views", "Stack, meta-learner on random folds"),
              ("Stack (forward folds), all 5 views", "Stack, meta-learner on forward folds"),
              ("FINAL: equal-weight average of 5 views", "\\textbf{Final: equal-weight average of 5 views}")]
GAP_AFTER = {"Structured only LR", "Structured+history(pit) LR C=0.03", "LightGBM tab(pit)+PCA16 emb",
             "ComponentNet emb+tab(pit) h=32 hid=128 drop=0.5", "Stack (forward folds), all 5 views"}
lines = []
best = {c: allres[c].min() for c in ["V LL", "S LL", "T LL"]}
for name, label in key_models:
    r_ = row_of(name)
    cells = [f"{r_[c]:.4f}" for c in ["V LL", "S LL", "T LL"]] + [f"{r_['V AUC']:.3f}", f"{r_['T AUC']:.3f}"]
    lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    if name in GAP_AFTER:
        lines.append(r"\addlinespace[1pt]")
open(RES / "table_models.tex", "w").write("\n".join(lines))

lines = []
for fam in ["text", "dense", "tab", "gbm", "net"]:
    d = selection[selection.family == fam].sort_values("(V+T)/2")
    r0 = d.iloc[0]
    lines.append(f"{BASE_LABEL[fam]} & {r0['config'].replace('_', ' ')} & {r0['V LL']:.4f} & {r0['T LL']:.4f} & {len(d)}" + r" \\")
open(RES / "table_selected.tex", "w").write("\n".join(lines))

lines = []
for name in abl_tab.model[1:]:
    r_ = row_of(name, abl_tab)
    lines.append(f"{name.replace('final without', 'without').replace('average of', 'only')} & "
                 + " & ".join(f"{r_[c]:.4f}" for c in ["V LL", "S LL", "T LL"]) + r" \\")
open(RES / "table_ablation.tex", "w").write("\n".join(lines))

lines = []
for c in REASONS + ["All annotated (terminated)", "Failed, completed (no reason)", "All failed trials"]:
    a, b = reason_mid.loc[c], reason_fin.loc[c]
    lines.append(f"{c} & {int(a['n'])} & {int(a['n I'])}/{int(a['n II'])}/{int(a['n III'])} & "
                 f"{a['frac pred. successful']:.2f} & {b['frac pred. successful']:.2f} & {a['mean P(success)']:.2f} & {b['mean P(success)']:.2f}" + r" \\")
    if c == "Other":
        lines.append(r"\midrule")
open(RES / "table_reasons.tex", "w").write("\n".join(lines))

lines = []
for ph in PHASES + ["all"]:
    a = alt_mid.loc[ph]
    lines.append(f"{ph if ph != 'all' else 'All'} & {a['Log Loss']:.3f} & {a['LL skill vs prior']:.3f} & {a['ROC-AUC']:.3f} {a['AUC 95% CI']} & "
                 f"{a['PR-AUC']:.3f} & {a['Brier']:.3f} & {a['ECE']:.3f} & {a['prec@top20%']:.2f} ({a['base rate']:.2f}) & {a['fail-recall@FPR10%']:.2f}" + r" \\")
open(RES / "table_altmetrics.tex", "w").write("\n".join(lines))

for nm, key in [("mid", "Midterm: TF-IDF phase-augmented LR"), ("fin", "FINAL: equal-weight average of 5 views"),
                ("stackF", "Stack (forward folds), all 5 views"), ("stackR", "Stack (random folds), all 5 views"),
                ("avgFive", "Equal-weight logit average of 5 views")]:
    r_ = row_of(key)
    for c, cn in [("V LL", "ValLL"), ("S LL", "SimLL"), ("T LL", "TempLL"), ("V AUC", "ValAUC"), ("T AUC", "TempAUC")]:
        M(f"{nm}{cn}", r_[c], "{:.4f}" if "LL" in c else "{:.3f}")
    for ph in PHASES:
        M(f"{nm}ValLL{ph}", r_[f"V LL {ph}"], "{:.3f}")
for nm, key in [("hintBioBERT", None)]:
    pass
M("hintSentences", "60,294"); M("nPool", len(pool), "{:,}")
for cv in ["random", "forward"]:
    c = STK[cv]["val"]["coef"].ravel(); k = len(allb)
    for i, ph in enumerate(PHASES):
        for j, b in enumerate(allb):
            M(f"w{cv.capitalize()}{b.capitalize()}{ph}", c[j] + c[k * (i + 1) + j], "{:.2f}")
r_ = pd.DataFrame(results).set_index("model")
for key, nm in [("Structured+history(oof) LR C=0.03", "tabOof"), ("Structured+history(pit) LR C=0.03", "tabPitSame"), (SEL["tab"], "tabPit"),
                ("Structured only LR", "tabNoHist"), ("LightGBM tab(oof)+PCA16 emb", "gbmOof"),
                (SEL["gbm"], "gbmPit"), ("ComponentNet emb+tab(oof)", "netOof"),
                (SEL["net"], "netPit"), ("ComponentNet emb, no history", "netNoHist"),
                (SEL["dense"], "dense"), ("MiniLM LR C=0.003", "minilm"),
                ("ComponentNet MiniLM emb+tab(pit) h=32", "netMinilm"), ("LightGBM tab(pit)", "gbmNoEmb"), ("LightGBM tab(pit)+PCA16 emb", "gbmPitSame"), ("ComponentNet emb+tab(pit) h=32 hid=128 drop=0.5", "netPitSame"),
                ("LightGBM tab(pit)+PCA16 emb+TF-IDF-LR score", "gbmStackText")]:
    M(f"{nm}V", r_.loc[key, "V LL"]); M(f"{nm}T", r_.loc[key, "T LL"]); M(f"{nm}S", r_.loc[key, "S LL"])
    M(f"{nm}TAUC", r_.loc[key, "T AUC"], "{:.3f}")

M("nExperiments", len(results) + len(stack_rows) + len(abl_rows), "{:d}")
with open(RES / "macros.tex", "w") as f:
    for k, v in sorted(macros.items()):
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"wrote {len(macros)} macros")
