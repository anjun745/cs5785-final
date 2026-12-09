from pathlib import Path
import json
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PHASES = ("I", "II", "III")
REASONS = ("Safety", "Funding", "Efficacy", "Recruitment", "Other")
MIDTERM = "Midterm LR"


def read_data(part, *files):
    with ZipFile(ROOT / f"cs-5785-final-2026-part-{part}.zip") as archive:
        return [pd.read_csv(archive.open(f"{name}.csv")) for name in files]


def icd_text(df):
    return df.icdcodes.fillna("").str.replace(r"([A-Z][0-9]{2})\.", r"\1 \1.", regex=True)


def word_blocks(train, evaluation):
    # These four vectorizers and weights reproduce the saved Midterm model.
    specs = [
        ("criteria", 1.0, dict(ngram_range=(1, 2), min_df=3, max_features=100000,
                               sublinear_tf=True, stop_words="english")),
        ("diseases_cleaned", 0.5, dict(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("drugs", 0.5, dict(min_df=2, sublinear_tf=True)),
        ("icd", 0.5, dict(min_df=2, token_pattern=r"[A-Z][0-9]{2}(?:\.[0-9A-Z]+)?",
                         lowercase=False)),
    ]
    fit_blocks, eval_blocks = [], []
    for field, weight, kwargs in specs:
        a, b = (icd_text(train), icd_text(evaluation)) if field == "icd" else (
            train[field].fillna(""), evaluation[field].fillna(""))
        vectorizer = TfidfVectorizer(**kwargs)
        fit_blocks.append(weight * vectorizer.fit_transform(a))
        eval_blocks.append(weight * vectorizer.transform(b))
    return fit_blocks, eval_blocks


def phase_features(x, phase):
    onehot = np.column_stack([phase == p for p in PHASES]).astype(float)
    return sparse.hstack([x, *(x.multiply(onehot[:, [i]]) for i in range(len(PHASES))),
                         sparse.csr_matrix(onehot)], format="csr")


def char_blocks(train, evaluation):
    fit_blocks, eval_blocks = [], []
    for field, weight, limit in [("criteria", 0.8, 65000),
                                  ("diseases_cleaned", 0.55, 25000),
                                  ("drugs", 0.65, 25000)]:
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                     min_df=3, max_features=limit, sublinear_tf=True,
                                     dtype=np.float32)
        fit_blocks.append(weight * vectorizer.fit_transform(train[field].fillna("")))
        eval_blocks.append(weight * vectorizer.transform(evaluation[field].fillna("")))
    return fit_blocks, eval_blocks


def metadata(df):
    criteria = df.criteria.fillna("").str.lower()
    features = {f"phase_{p}": df.phase.eq(p) for p in PHASES}
    features["combined_phase"] = df.phase_detail.fillna("").str.count(r"phase")
    features["protocol_length"] = criteria.str.len()
    features["protocol_lines"] = criteria.str.count(r"\n")
    features["number_count"] = criteria.str.count(r"\d+(?:\.\d+)?")
    for field in ("drugs", "diseases_cleaned", "icdcodes", "matched_drugs",
                  "drug_targets", "drug_actions", "drug_pathways"):
        s = df[field].fillna("")
        features[f"{field}_length"] = s.str.len()
        features[f"{field}_separators"] = s.str.count(r"[,;]")
    for term in ("randomized", "placebo", "washout", "prior", "metastatic",
                 "healthy", "pregnan", "chemotherapy", "organ function",
                 "measurable disease", "performance status", "consent",
                 "histologically", "age", "cohort", "refractory"):
        features[term] = criteria.str.count(re.escape(term))
    return pd.DataFrame(features, index=df.index).to_numpy(dtype=float)


def neighbor_probabilities(a, b, train, evaluation):
    # Shifted cosine-distance weighting with phase-prior smoothing.
    # Retrieve high-similarity trials on field-wise word TF-IDF.
    prior = train.groupby("phase").label.mean()
    result = np.empty(len(evaluation))
    train_phase = train.phase.to_numpy()
    labels = train.label.to_numpy()
    for start in range(0, len(evaluation), 128):
        stop = min(start + 128, len(evaluation))
        phases = evaluation.phase.iloc[start:stop].to_numpy()
        similarity = (b[start:stop] @ a.T).toarray() / 1.75
        similarity *= np.where(phases[:, None] == train_phase, 1.0, 0.88)
        idx = np.argpartition(similarity, -24, axis=1)[:, -24:]
        nearest = np.take_along_axis(similarity, idx, axis=1)
        weight = np.maximum(nearest - 0.15, 0) ** 2 / (1.05 - nearest) ** 2
        result[start:stop] = ((weight * labels[idx]).sum(axis=1) + 0.4 * prior.loc[phases])
        result[start:stop] /= weight.sum(axis=1) + 0.4
    return result


def predict_models(train, evaluation):
    words_a, words_b = word_blocks(train, evaluation)
    a, b = (sparse.hstack(blocks, format="csr") for blocks in (words_a, words_b))
    a_phase, b_phase = (phase_features(x, df.phase.to_numpy())
                        for x, df in ((a, train), (b, evaluation)))
    model = LogisticRegression(C=1.0, solver="liblinear", max_iter=5000)
    preds = {MIDTERM: model.fit(a_phase, train.label).predict_proba(b_phase)[:, 1]}
    preds["Phase prior"] = evaluation.phase.map(train.groupby("phase").label.mean()).to_numpy()
    preds["Neighbors"] = neighbor_probabilities(a, b, train, evaluation)

    chars_a, chars_b = char_blocks(train, evaluation)
    train_text, eval_text = (phase_features(sparse.hstack(blocks, format="csr"), df.phase.to_numpy())
                            for blocks, df in ((words_a + chars_a, train), (words_b + chars_b, evaluation)))
    for c in (0.5, 1, 2, 4):
        lr = LogisticRegression(C=c, solver="liblinear", max_iter=5000)
        preds[f"Word+char LR C={c:g}"] = lr.fit(train_text, train.label).predict_proba(eval_text)[:, 1]

    svd = TruncatedSVD(n_components=48, n_iter=7, random_state=17)
    dense_train = np.column_stack([metadata(train), svd.fit_transform(a)])
    dense_eval = np.column_stack([metadata(evaluation), svd.transform(b)])
    for leaves in (7, 15):
        tree = HistGradientBoostingClassifier(max_iter=240, learning_rate=0.045,
                                              max_leaf_nodes=leaves, min_samples_leaf=30,
                                              l2_regularization=4, random_state=17,
                                              early_stopping=False)
        preds[f"Boosted SVD+metadata L={leaves}"] = tree.fit(dense_train, train.label).predict_proba(dense_eval)[:, 1]
    return preds


def metric_row(y, p):
    return dict(log_loss=log_loss(y, p), roc_auc=roc_auc_score(y, p),
                average_precision=average_precision_score(y, p), brier=brier_score_loss(y, p))


def select_model(validation, preds):
    loss = {name: log_loss(validation.label, p) for name, p in preds.items()}
    linear = min((n for n in preds if n.startswith("Word+char")), key=loss.get)
    tree = min((n for n in preds if n.startswith("Boosted")), key=loss.get)
    recipes = {name: {name: 1.0} for name in preds if name not in {MIDTERM, "Phase prior"}}
    for reference in (MIDTERM, linear):
        for tree_weight in (0, 0.15, 0.30, 0.50):
            for neighbor_weight in (0, 0.10, 0.20):
                if tree_weight or neighbor_weight:
                    recipe = {reference: 1 - tree_weight - neighbor_weight}
                    if tree_weight:
                        recipe[tree] = tree_weight
                    if neighbor_weight:
                        recipe["Neighbors"] = neighbor_weight
                    prefix = "Midterm" if reference == MIDTERM else "Word+char"
                    recipes[f"{prefix} blend T={tree_weight:g}, N={neighbor_weight:g}"] = recipe
    candidates = {name: combine(recipe, preds) for name, recipe in recipes.items()}
    chosen = min(candidates, key=lambda name: log_loss(validation.label, candidates[name]))
    return chosen, recipes[chosen], candidates


def combine(weights, predictions):
    return sum(weight * predictions[name] for name, weight in weights.items())


def bootstrap_delta(validation, baseline, final):
    y = validation.label.to_numpy()
    loss_delta = -(y * np.log(final / baseline) + (1 - y) * np.log((1 - final) / (1 - baseline)))
    rng = np.random.default_rng(17)
    boot = np.column_stack([rng.choice(loss_delta[validation.phase.eq(p)],
                                       (4000, validation.phase.eq(p).sum())) for p in PHASES])
    return np.quantile(boot.mean(axis=1), [0.025, 0.975]).tolist()


def main():
    train, validation, test, sample = read_data(2, "outcome_train", "outcome_val",
                                               "outcome_test", "sample_submission")
    reasons, = read_data(1, "stopping_reason_val")
    assert [len(df) for df in (train, validation, test)] == [8037, 1013, 1500]
    assert sum(map(len, (train, validation, test))) == pd.concat([train.ID, validation.ID, test.ID]).nunique()
    assert sample.ID.equals(test.ID)

    print("Fitting candidates on 8,037 training records", flush=True)
    validation_preds = predict_models(train, validation)
    selected, recipe, candidates = select_model(validation, validation_preds)
    print(f"Selected {selected}: {recipe}", flush=True)
    final = candidates[selected]
    summaries = {**validation_preds, **candidates}
    pd.DataFrame([{"model": name, **metric_row(validation.label, p)}
                  for name, p in summaries.items()]).sort_values("log_loss").to_csv(
                      HERE / "validation_metrics.csv", index=False)
    compared = validation[["ID", "phase", "label"]].assign(midterm=validation_preds[MIDTERM], final=final)
    compared.to_csv(HERE / "validation_predictions.csv", index=False)
    annotated = reasons.merge(compared, on="ID", how="left", validate="one_to_one")
    assert len(annotated) == 198 and annotated.label.eq(0).all()
    rows = []
    for reason in REASONS:
        group = annotated.loc[annotated[reason].eq(1)]
        rows.append({"reason": reason, "n": len(group), **{
            model: int(group[model].ge(0.5).sum()) for model in ("midterm", "final")}})
    errors = pd.DataFrame(rows)
    errors.assign(midterm_fraction=errors.midterm / errors.n,
                  final_fraction=errors.final / errors.n).to_csv(
                      HERE / "stopping_reason_errors.csv", index=False)
    phase_metrics = {p: {model: metric_row(g.label, g[model]) for model in ("midterm", "final")}
                     for p, g in compared.groupby("phase")}
    summary = {
        "selection": selected, "weights": recipe,
        "delta_log_loss_ci": bootstrap_delta(validation, compared.midterm.to_numpy(), final),
        "phase_metrics": phase_metrics,
        "splits": {k: df.groupby("phase").agg(n=("ID", "size"), success=("label", "mean"),
                                           year_min=("start_year", "min"), year_max=("start_year", "max")).to_dict("index")
                   for k, df in (("train", train), ("validation", validation),
                                 ("test", test.assign(label=np.nan)))},
        "annotated_multiple": int(annotated[list(REASONS)].sum(axis=1).gt(1).sum()),
    }
    # The chosen method and its weights are fixed before this train+validation refit.
    print("Refitting on 9,050 labeled records", flush=True)
    p = combine(recipe, predict_models(pd.concat([train, validation], ignore_index=True), test))
    assert np.isfinite(p).all() and np.all((p > 0) & (p < 1))
    sample.assign(label=p).to_csv(ROOT / "final_part2_submission.csv", index=False)
    # Avoid NaN in the report's machine-readable input.
    for values in summary["splits"]["test"].values():
        values.pop("success")
    (HERE / "experiment_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("Saved Part 2 predictions and validation results.", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
