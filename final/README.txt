CS5785 / ECE 5414 / ORIE 5750 final project

Part 1 — Pretrained HINT
Open HINT_Final_Project.ipynb in a CPU Colab session. Upload the Part 1 ZIP
or upload outcome_test.csv and hint_smiles.csv. Run all cells. The notebook
downloads the course BioBERT cache and the pinned HINT code and checkpoints,
then exports hint_part1_submission.csv.

Reference: Fu et al., Patterns 3(4), 100445 (2022).
https://doi.org/10.1016/j.patter.2022.100445
https://github.com/futianfan/clinical-trial-outcome-prediction

Part 2 — Outcome prediction and validation
Keep the two competition ZIPs in the parent directory of this final folder.
Use Python 3.15 with the versions in requirements.txt. From this folder run:

    python -m pip install -r requirements.txt
    python experiments.py
    python figures.py

The experiment writes final_part2_submission.csv in the parent directory.
The CSVs in this folder contain validation metrics, per-trial probabilities,
and the stopping-reason analysis. The reason groups can overlap. The final
model and its weights are selected by validation log loss, then refit on
the combined training and validation sets for test inference.

The Midterm baseline reproduces the saved model specification using the
Final archives. When joined by ID, the Final and Midterm files share the
same splits and outcome labels, but the ICD code field differs on some rows.

Both Kaggle CSVs use the original test ID order and a success probability
in the label column. Official test log loss is available after Kaggle scores
an upload.
