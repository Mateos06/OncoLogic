# Beat the Baseline · Breast Cancer Classification

Team C / Group 3 asks whether combining measurements detects more malignant tumours than a rule based on perimeter alone, and how many additional false alarms it raises. Malignant is the positive class. Recall is the primary measure, with precision and F1 reported alongside.

Open the [executed notebook](notebook.ipynb) for the analysis or the [one-page poster](poster.pdf) for the finding. The [raw CSV](data/raw/breast_cancer.csv) preserves the scikit-learn encoding (0 malignant, 1 benign). Its 569 images represent 212 malignant and 357 benign tumours. The 30 numeric columns describe ten nuclear characteristics as means, standard errors and averages of the three largest measurements.

The stratified 80/20 split uses seed 42. Five stratified training folds compare an always-benign baseline, a single-measurement rule refitted by F1 in each fold, a plain logistic reference, tuned logistic regression and a tuned tree. On the complete training set the rule selects worst perimeter > 112.5. The selected tree uses Gini impurity, depth 5, minimum leaf size 5 and balanced weights. The final model standardises all 30 features and fits L2 logistic regression with C = 0.1 and balanced weights. Training F1 determined its configuration. Its 0.30 cutoff was the lowest candidate with at least 90% development precision. Supplementary nested CV and sparse L1 models use training data only.

## Frozen test result

Logistic regression caught 41 of 42 malignant tumours (97.6% recall, 95% bootstrap interval 92.1–100%). The perimeter rule caught 30 (71.4%, interval 56.8–84.8%). The paired gain was 26.2 percentage points (95% interval 12.5–40.0), with three additional false alarms. Final precision was 89.1% (80.0–97.7%) and F1 was 0.932. The default 0.50 cutoff caught the same 41 with zero false alarms. The lower cutoff helped recall only in development. The supplementary L1 search qualified a 14-feature candidate at C = 0.5 on training folds.

## Reproduction

Use Python 3.14 and create an environment with `python -m venv .venv`. Activate it using `.venv\Scripts\activate` on Windows Command Prompt or `source .venv/bin/activate` on Linux/macOS. From this directory run:

```bash
python -m pip install -r requirements.txt
python -m nbconvert --to notebook --execute --inplace notebook.ipynb --ExecutePreprocessor.timeout=1200
```

Alternatively, select the environment as the notebook kernel in VS Code and run all cells. The final cell uses [poster.py](poster.py) to regenerate the PDF. The notebook checks the cached rows against the dataset bundled with scikit-learn. The environment requires installation before offline execution.

## Scope and attribution

The original notebook examined the full dataset before splitting, and its test results were available during revision. The frozen comparison reproduces that experiment. Bootstrap intervals quantify sampling uncertainty on this dataset with fixed predictions. No independent clinical validation is available.

Wolberg, Mangasarian, Street & Street (1993), [Breast Cancer Wisconsin (Diagnostic), UCI](https://doi.org/10.24432/C5DW2B), CC BY 4.0. The CSV reproduces the [scikit-learn copy](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html). [Project 4 assignment](https://evisp.github.io/ml-handbook/projects/beat-the-baseline/).
