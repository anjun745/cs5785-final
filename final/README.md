# CS5785 Final Project — code

| file | what it does |
|---|---|
| `HINT_Final_Project_executed.ipynb` | Part 1.2 — course notebook with `to_hint_inputs` completed; runs the pretrained HINT Phase I/II/III checkpoints on the 1,500 test trials (Colab, or locally: it uses `./hint_work` when `/content` does not exist). Output: `submissions/part1_hint_submission.csv`. |
| `final_project.ipynb` | Everything else: data overview, Part 1.3–1.4 (stopping-reason error analysis, metrics beyond log loss), Part 2 experiments, ablations, stacking, the Kaggle Part 2 submission, all figures (`figures/`) and the numbers used by the report (`results/macros.tex`, `results/all_results.csv`). Generated from `final_project.py` by `build_notebook.py`. |
| `common.py` | data loading, the Midterm model (unchanged from the Midterm notebook), metrics, prior-shift utilities, similarity-reweighted validation |
| `features.py` | structured features and the point-in-time / out-of-fold historical-success encoder |
| `models.py` | base learners (TF-IDF LR, PubMedBERT LR, struct+history LR, LightGBM, PyTorch ComponentNet) and the stacking meta-learner |
| `embed.py` | sentence-encoder embeddings of criteria items, diseases and drugs → `cache/emb_<model>.npz` |

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.9.1 numpy==2.2.6 scipy==1.15.3 pandas==2.3.3 scikit-learn==1.7.2 matplotlib==3.10.6 \
            rdkit==2025.9.1 icd10-cm==0.0.5 gdown==5.2.0 lightgbm sentence-transformers nbformat nbconvert ipykernel
# data: unzip the Kaggle Part 1 zip into ../data/part1/
python embed.py pubmedbert        # ~6 min on Apple MPS / a Colab GPU
python embed.py minilm            # ~1 min (only used in one ablation)
jupyter nbconvert --to notebook --execute --inplace HINT_Final_Project_executed.ipynb
python build_notebook.py final_project.py final_project.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 final_project.ipynb
```

Experiment results are cached in `cache/exp_*.pkl` and `cache/stack_*.pkl`; delete them to recompute from scratch
(about 1.5 h on a laptop CPU).
