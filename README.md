# Baseline Predictive Pipeline -- ETAI

**Name:** Ulaş Keskin  
**Student number:** 20260612

Week 2: 

Logistic regression achieved better test accuracy than the decision tree (67.9% vs 62.7%) in the saved runs. The tree trained faster: about 0.015 s versus 0.206 s for logistic regression. I think logistic regression generalised better because its simpler, regularised model reduced overfitting: its train/test accuracy was 67.9%/67.9%, compared with the tree's 82.9%/62.7%. Logistic regression therefore performed better on this split, while the tree was faster; but since tree was overfitting it makes much more sence to go with logistic regression.

Week 3:

Cleaning removed duplicates and redundant columns, standardised categories, and marked invalid values as missing. Test accuracy decreased for both models: from 63.1% to 60.4% for the decision tree and from 67.9% to 65.5% for logistic regression. I still think logistic regression generalised better: its cleaned train/test accuracy was 67.8%/65.5%, compared with the tree's 79.9%/60.4%. However, cleaning changed which rows were included in the test set, so these decreases do not necessarily mean cleaning made the models worse.

Week 4:

This week, I replaced dropping rows with missing values with median imputation for numeric features and most-frequent imputation for categorical features. I also added missingness flags for `priors_count` and `c_charge_degree`, target encoding, and robust scaling, with preprocessing and the model fitted together in one Pipeline using only development data. Compared with Week 3, logistic regression's train/test accuracy changed from 67.8%/65.5% to 67.6%/65.8%. Test accuracy increased by 0.3 percentage points, while the train/test gap decreased from 2.3 to 1.8 percentage points. However, retaining incomplete records changed the test set from 1,188 to 1,443 rows, so this is not a comparison on identical examples and does not prove that the new recipe improved performance. Recall for the recidivism class also decreased from 0.51 to 0.48. I think the main improvement is the preprocessing approach: it keeps more data and learns imputation, encoding, and scaling from training data only. The challenge below adds cross-validation within the development set to assess how stable the results are.

### Challenge

Before cross-validation, the Week 4 logistic regression pipeline reported 65.8% test accuracy from one split (Week 3: 65.5%). After adding stratified 5-fold CV around the whole Pipeline, development-set validation accuracy was **67.2% ± 1.3 percentage points** (mean ± sample standard deviation), with a mean train–validation gap of **0.3 percentage points**, compared with the previous 1.8-point train–test gap. I trust CV more for comparing recipes because every development row is evaluated out of fold and preprocessing is relearned inside each fold. This is a change in evaluation, not proof of better predictions: CV uses different evaluation rows and training subsets, while the 1,443-row test set stays excluded from CV and was not rescored.

Week 5:

This week, I added hyperparameter tuning with Optuna for logistic regression's `C` and the decision tree's `max_depth`, `min_samples_leaf`, and `criterion`. Comparing baseline CV with tuned nested CV, logistic regression accuracy barely changed (67.2% to 67.3%), while the decision tree improved from 61.1% to 67.5%. The selected tree settings were `max_depth=9`, `min_samples_leaf=101`, and `criterion=gini`. I think the tree improved much more because it was overfitting before, and tuning reduced this: its mean train–validation gap fell from 8.4 to 0.9 percentage points. The tuned tree scored slightly higher than logistic regression, but the difference is too small relative to fold variability to call it a clear winner. The test set was not used.

Week 6:

### Ensembles

*Accuracy on the same five stratified development folds; mean ± sample std; gap = train − validation; tuning: 30 Optuna trials, five inner folds*

| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Tuning score (best trial) | Chosen hyperparameters |
|---|---|---|---|---|
| Logistic regression | 0.672 ± 0.013 (+0.003) | 0.673 ± 0.016 (+0.004) | 0.678 | `C=0.071542` |
| Decision tree | 0.611 ± 0.015 (+0.084) | 0.675 ± 0.020 (+0.009) | 0.680 | `max_depth=9`, `min_samples_leaf=101`, `criterion=gini` |
| Random forest | 0.652 ± 0.019 (+0.081) | 0.678 ± 0.014 (+0.011) | 0.683 | `max_depth=22`, `min_samples_leaf=42`, `max_features=0.5`; 200 trees fixed |
| Oblique random forest | 0.650 ± 0.009 (+0.113) | 0.681 ± 0.013 (+0.009) | 0.683 | Tree: `max_depth=4`, `min_samples_leaf=2`; projection: `n_components=10`; 200 trees fixed |
| AdaBoost | 0.676 ± 0.012 (+0.006) | 0.682 ± 0.016 (+0.005) | 0.685 | Base tree: `max_depth=4`; `n_estimators=226`, `learning_rate=0.177132` |

I would choose tuned AdaBoost provisionally because it has the highest mean accuracy, but its 0.001 lead over the oblique forest is smaller than the fold standard deviations, so there is no clear winner.
Tuning reduces the forests' train–validation gaps from 0.081/0.113 to 0.011/0.009, showing much less overfitting.
The random forest's large leaves and the oblique forest's shallow trees limit complexity, while AdaBoost uses depth-4 learners with a small learning rate over 226 rounds.
I would report AdaBoost's nested CV accuracy of **0.682 ± 0.016** as the performance estimate; the locked test set remains unevaluated.

Week 7:

This week, I added gradient boosting, HistGradientBoosting and a Naive Bayes baseline. I also replaced accuracy-only evaluation with eight metrics, kept out-of-fold probabilities for the classification and fairness reports, and added a confusion matrix and a persistent scoreboard.

### Scoreboard

*ROC-AUC on the same five stratified development folds; mean ± sample std; tuning: 30 Optuna trials, five inner folds; target encoding, robust scaling and seed 42. The dummy has no tuning search space.*

| Model | Default CV ROC-AUC | Tuned nested CV ROC-AUC | Dummy floor |
|---|---|---|---|
| Dummy | 0.500 ± 0.000 | — | 0.500 |
| Logistic regression | 0.718 ± 0.014 | 0.718 ± 0.014 | 0.500 |
| Naive Bayes | 0.685 ± 0.011 | 0.715 ± 0.011 | 0.500 |
| Decision tree | 0.612 ± 0.017 | 0.716 ± 0.015 | 0.500 |
| Random forest | 0.684 ± 0.020 | 0.727 ± 0.016 | 0.500 |
| Oblique random forest | 0.686 ± 0.018 | 0.727 ± 0.015 | 0.500 |
| AdaBoost | 0.723 ± 0.016 | 0.726 ± 0.014 | 0.500 |
| Gradient boosting | 0.727 ± 0.015 | 0.728 ± 0.015 | 0.500 |
| HistGradientBoosting | 0.717 ± 0.020 | 0.728 ± 0.015 | 0.500 |

Tuning improved the decision tree most, from 0.612 to 0.716 ROC-AUC, while logistic regression stayed around 0.718. Both boosters reached **0.728 ± 0.015**, close to the forests at 0.727 and AdaBoost at 0.726; these small differences relative to fold variability do not establish a clear winner. I would provisionally keep gradient boosting and report its nested CV ROC-AUC of **0.728 ± 0.015**. These ROC-AUC scores are not directly comparable with Week 6's accuracy scores, and the 1,443-row test set remains unevaluated.

I chose ROC-AUC because it measures how well the model ranks reoffenders above non-reoffenders across decision thresholds. I also report the other seven metrics and group-level false-positive rates because ranking performance alone does not describe errors at the chosen threshold or fairness.

The full runs are saved in `results/runs.csv`, with this week's nine-model comparison in `results/week7/scoreboard.csv`.

Week 8:

With 30 Optuna trials per search and the same five outer/five inner development folds, tuned XGBoost achieved **0.7256 ± 0.0126 ROC-AUC with selection** and **0.7290 ± 0.0136 without selection** (mean ± sample standard deviation).
The corrected paired test gave a mean difference of **−0.00346** (with minus without selection), **t = −1.276, p = 0.271**, with selection scoring higher in one of five folds; this does not establish a difference or prove equivalence.
Final tuning chose `min_votes=1` and kept only **age and priors_count**, reducing the inputs from 10 transformed features to 2.
The smaller model has a slightly lower mean score, but I would provisionally keep selection on for simpler explanations while acknowledging that these five folds cannot rule out a small performance loss.
Both tuned runs are recorded in `results/runs.csv` and `results/week8/scoreboard.csv`, the test is saved in `results/week8/comparison.json`, and the 1,443-row test set remains unevaluated.

Week 9:

### Beyond COMPAS

This week, I followed **Option A** and adapted the pipeline to predict Adult income (`income_over_50k`). I added `config_adult.yaml` and a config argument to the entry point: `python main.py config_adult.yaml` runs Adult, while `python main.py` still runs COMPAS. Adult reports and its scoreboard are saved separately in `results/adult/`. I first checked the pipeline with tuning off, then enabled it for the final comparison.

| What broke | Why | How I fixed it |
|---|---|---|
| Choosing a second dataset | The entry point always loaded `config.yaml` | Added an optional config argument, keeping the original default. |
| Cleaning Adult categories | Placeholder cleaning only visited columns in `canonical_categories` | Added Adult category entries to the config so `?` becomes missing. |
| Reusing COMPAS settings | Its age limit and feature lists did not fit Adult | Added Adult validity rules, all `v01`–`v25` features and missingness flags for `workclass` and `occupation`. |
| Fairness reporting | It always expected COMPAS's `score_text` | Kept group FPR reporting and made the COMPAS comparison conditional on that column being present. |
| Predicting unlabelled data | The pipeline stopped after refitting | Added configurable prediction export using the same cleaning and fitted pipeline, without dropping or deduplicating rows. |

I audit fairness by **sex** and exclude both sex and race from the model, although this does not remove proxy information or establish fairness. I also exclude `id` and `fnlwgt`, and keep `education_num` instead of the redundant `education` column. Cleaning produces the expected missing counts of **379, 381 and 86** for `workclass`, `occupation` and `native_country`, while retaining the 74 people aged 17 and all 29 capital gains of 99999.

*Development-set scores on the same five stratified folds; mean ± sample std; tuning: 30 Optuna trials, five inner folds; target encoding, robust scaling and seed 42. F1 is for class 1 at threshold 0.5.*

| XGBoost recipe | Evaluation | ROC-AUC | Accuracy | F1 | Final features |
|---|---|---|---|---|---|
| Untuned, with selection | CV | 0.9128 ± 0.0170 | 0.8635 ± 0.0116 | 0.6847 ± 0.0314 | 8/37 |
| Tuned, with selection | Nested CV | **0.9085 ± 0.0146** | **0.8581 ± 0.0094** | **0.6692 ± 0.0333** | 8/37 |
| Tuned, without selection | Nested CV | 0.9073 ± 0.0150 | 0.8606 ± 0.0143 | 0.6671 ± 0.0391 | 37/37 |
| Required | Same run | ≥ 0.90 | ≥ 0.855 | ≥ 0.66 | — |

The tuned model with selection reaches all three targets in the same run. Final tuning chose `min_votes=1` and kept **age, education_num, capital_gain, capital_loss, hours_per_week, marital_status, occupation and relationship**; none of the `v` columns were kept. The corrected paired test gave a mean ROC-AUC difference of **+0.001149** (with minus without selection), **t = 0.827, p = 0.455**, with selection scoring higher in three of five folds; this does not establish a difference or prove equivalence. The dummy ROC-AUC floor is 0.500; always predicting income ≤ 50K gives 0.7606 accuracy and 0 positive-class F1.

The hardest assumption to find was that placeholder cleaning silently skipped categorical columns missing from the config's category map. Correct cleaning, complete feature lists and the existing XGBoost recipe were enough for the untuned baseline to reach all three targets. Tuning also passed, but did not improve the baseline mean, so I do not think it made this recipe better. I would provisionally keep the tuned model with selection because it meets the targets with eight inputs and simpler explanations, while recognising that five folds do not establish equal performance.

Run `python compare_feature_selection.py config_adult.yaml` to reproduce the tuned comparison. The runs are recorded in `results/adult/runs.csv` and `results/adult/comparison/scoreboard.csv`, with the corrected test in `results/adult/comparison/comparison.json`. After refitting on all 4,800 development rows, the selected model produced `results/adult/predictions.csv`: **2,000 rows** in the original ID order, containing `id`, probability and a 0/1 prediction. The 1,200-row test set remains unevaluated; all 11 regression tests passed, and COMPAS's OOF probabilities stayed exactly the same.

Week 10:

### Missing values

This week, I added configurable numeric imputers and moved scaling before imputation, so KNN compares features on a common scale. The imputers learn only from feature values inside each training fold; categorical mode imputation and the missingness flags stay in the pipeline.

*ROC-AUC on the same five stratified development folds; mean ± sample std; XGBoost with 300 trees, learning rate 0.05 and depth 4; feature selection with `min_votes=2`; target encoding, robust scaling and seed 42; tuning off. KNN uses 5 neighbours; iterative and random-forest imputation use at most 10 iterations, with 50 trees per column for the forest.*

| Numeric imputer | CV ROC-AUC | Corrected p vs median |
|---|---|---|
| Median | 0.7207 ± 0.0127 | — |
| KNN | 0.7199 ± 0.0144 | 0.784 |
| Iterative (one completed dataset) | 0.7206 ± 0.0137 | 0.934 |
| Random forest | 0.7212 ± 0.0133 | 0.677 |

Random-forest imputation had the highest mean, but its **0.000426** lead over median gave **t = 0.448, p = 0.677** in the corrected paired test (forest minus median), which does not establish an improvement. I would keep **median** because it is simpler and avoids fitting a model for each incomplete column when these folds show no clear gain. Five folds do not prove equivalence, and some forest fits reached the configured 10-iteration limit without meeting the convergence criterion.

Run `python compare_imputers.py` to reproduce the four runs on the same folds. Their scores are saved in `results/runs.csv` and `results/week10/scoreboard.csv`; all six pairwise corrected tests are in `results/week10/comparison.json`. These are our pipeline's measured results, rather than the supplied prerun scores, and the 1,443-row test set remains unevaluated.

### Predicting new data

```bash
python main.py
python predict.py data/compas_new_people.csv predictions.csv
```

The first command refits the median recipe on all 5,771 development rows and saves the whole fitted pipeline to `models/model.joblib`, with its temporary cache disabled. The second loads that file without training and writes **20 rows**, containing `id`, `probability` and a 0/1 `prediction` at threshold 0.5. Missing values and the unseen charge category `X` are handled, both repeated-person records are kept, and input ID order is preserved. Reloading the saved pipeline preserves its probabilities exactly; all 11 regression tests passed. The model folder and generated `predictions.csv` are ignored by Git; Adult uses its own `models/adult.joblib` path and supports `predict.py --config config_adult.yaml`.

Week 11:

### Outliers

This week, I added `AnomalyScore` after preprocessing and before feature selection. Isolation Forest and LOF fit inside each training fold and append one score. The method is set in `config.yaml` (default `none`) and recorded in the run reports and `results/runs.csv`.

Before the experiment, I expected little ROC-AUC gain because the detectors use existing features. I expected the highest-scoring 5% to reoffend more often.

*XGBoost on the same five stratified development folds, seed 42, tuning off and `min_votes=2`. ROC-AUC is mean ± sample std. The top 5% uses out-of-fold anomaly scores.*

| Anomaly method | CV ROC-AUC | Corrected p vs none | Top 5% reoffended | Rest reoffended |
|---|---|---|---|---|
| `none` | 0.7207 ± 0.0127 | — | — | — |
| Isolation Forest | 0.7133 ± 0.0122 | 0.323 | 58.8% (170/289) | 44.3% |
| LOF | 0.7164 ± 0.0169 | 0.219 | 57.1% (165/289) | 44.4% |

As expected, the highest-scoring group reoffended more often for both methods. Neither score improved mean ROC-AUC, and the paired tests give limited evidence about the decreases. Both final feature selectors kept age and prior count and dropped the anomaly score. Each saved pipeline produced **20 rows** with `predict.py` on `data/compas_new_people.csv`. All 11 regression tests passed.

Week 12:

### Time-dependent data

This week, I used daily Beijing PM2.5 and weather to predict whether any of the next seven days would exceed 150 µg/m³. Days with fewer than 18 PM2.5 readings were marked missing. Targets with missing future readings were excluded unless an observed day already exceeded the threshold.

*Mean ROC-AUC for logistic regression on five chronological development folds with a seven-day calendar gap, except for the split controls.*

| Experiment | ROC-AUC |
|---|---|
| Chronological baseline | 0.5896 |
| Shuffled folds (leaky) | 0.6587 |
| No gap (leaky) | 0.5897 |
| Forward fill | 0.5881 |
| Expanding median | 0.5900 |
| Interpolation (leaky) | 0.5990 |
| Past-only seven-day mean | 0.5979 |
| Centred seven-day mean (leaky) | 0.7418 |

The centred window gave the largest apparent gain because it can see future pollution. The past-only window improved mean CV ROC-AUC by **0.0083**. On the separate December 2013–November 2014 period, pooled ROC-AUC was **0.7884** with one fit and **0.8101** with monthly retraining. Run `python compare_time_dependent.py` to reproduce the experiment.

This is the **starting point** for your semester project: a small but *complete* predictive pipeline -- every piece a real project needs (entry point, config, data loading, preprocessing, model, evaluation), just kept as simple as possible for now.

The task: predict two-year recidivism using ProPublica's COMPAS
dataset -- the data behind a real 2016 investigation into a risk-
assessment algorithm actually used by US courts to help inform bail and sentencing decisions. See `data/README.md` for the full problem description and a complete data dictionary before you start.

It has some **deliberately weak spots**. Part of your work this
semester is finding them and making them better -- see the pipeline progress table below, which tracks what changes and why as the weeks
go on.

## Project structure

```
.
├── main.py                # entry point: run the whole pipeline
├── predict.py             # predict a new CSV with the saved pipeline
├── models/                # fitted pipelines (local, ignored by Git)
├── config.yaml             # all tunable settings live here
├── requirements.txt
├── src/
│   ├── data.py             # loading
│   ├── preprocessing.py    # cleaning, dev/test split, imputation/encoding/scaling
│   ├── model.py             # model construction
│   ├── evaluate.py         # accuracy metrics + fairness check
│   └── results.py          # saves each run's report to disk
├── results/                # scoreboard CSVs + generated run reports
└── data/
    ├── compas_two_year_recidivism.csv
    └── README.md            # problem description + full data dictionary
```

## Pipeline progress

This table is updated after each practical class, so you can always see what changed in the pipeline and why -- it's a running log, not a fixed syllabus.

| Week | Practical class focus | Added to the pipeline |
|------|------------------------|------------------------|
| 2 | Introduction & baseline pipeline | Initial version: project structure, a single naive train/test split (no cross-validation), minimal preprocessing (drop rows with missing values, one-hot encode categoricals), logistic regression baseline, a first (deliberately simple) fairness check comparing our model's and COMPAS's own false-positive rate by race, train-vs-test accuracy reporting (to start spotting overfitting), and each run's full report saved automatically to `results/` |
| 3 | Data cleaning | Configurable placeholder handling, numeric conversion, validity rules, category standardisation, duplicate removal, and redundant-column removal before preprocessing; before/after results discussed above. |
| 4 | Preprocessing recipe | Row-preserving cleaning; training-only deduplication; locked dev/test split; MNAR flags; train-fitted imputation, encoding and scaling in one model Pipeline; dummy and random forest models; stratified 5-fold CV with out-of-fold classification and fairness reports. |
| 5 | Hyperparameter tuning | Optuna search for logistic regression and decision tree, nested CV for evaluation, nested out-of-fold reports, and final tuning/refit on all development rows. |
| 6 | Ensembles | Added oblique random forest and AdaBoost; ensemble tuning and nested CV comparison across five models. |
| 7 | Boosting and evaluation metrics | Added gradient boosting, HistGradientBoosting and Naive Bayes; eight metrics, ROC-AUC selection, out-of-fold probabilities and confusion matrix, plus a persistent scoreboard with a dummy floor and nested tuning results. |
| 8 | XGBoost and feature selection | Added XGBoost and VoteSelector inside the Pipeline; joint nested tuning of model parameters and vote threshold, temporary caching, kept-feature reporting, and a corrected paired comparison of tuned XGBoost with/without selection. |
| 9 | Beyond COMPAS — Adult income (Option A) | Separate dataset configuration and outputs, optional COMPAS fairness comparison, row-preserving prediction export, and tuned feature-selection comparison on Adult. |
| 10 | Missing values and deployment | Configurable numeric imputers with scaling before imputation, paired CV comparisons, saved fitted pipelines and a command-line prediction script. |
| 11 | Outliers | Added fold-fitted Isolation Forest and LOF scores, anomaly-method reporting, and a paired COMPAS comparison. |
| 12 | Time-dependent data | Added a Beijing PM2.5 experiment with chronological folds, a seven-day gap, past-only features, and monthly walk-forward evaluation. |

## Environment setup

You only need to do this once per machine.

### macOS / Linux
On macOS, install XGBoost's OpenMP runtime with `brew install libomp` before running the pipeline.

```bash
python3 -m venv venv                 # creates an isolated Python environment in a folder called "venv"
source venv/bin/activate             # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```

### Windows -- PowerShell
```powershell
python -m venv venv                  # creates an isolated Python environment in a folder called "venv"
venv\Scripts\activate                # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```
If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Windows -- cmd.exe
Same three steps as above, just with cmd's own activation command:
```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

Once the environment is active you'll see `(venv)` at the start of your prompt. To leave it later, run `deactivate` (same command on every OS).

### Every time after the first

Creating the environment and installing packages only needs to happen once, ever. Every other time you sit down to work -- a new terminal window, the next practical class, tomorrow -- you don't repeat any of the steps above. From the project's root folder, you just need to:

**macOS / Linux**
```bash
source venv/bin/activate
python main.py
```

**Windows**
```powershell
venv\Scripts\activate
python main.py
```

That's it -- activate, then run. If you don't see `(venv)` at the start of your prompt, the environment isn't active and `python main.py` may use the wrong Python (or fail to find a package) entirely.

## Running the pipeline

With the environment active (see above), from the project's root
folder, on any OS:
```bash
python main.py
```

This loads `config.yaml`, cleans the data, locks away 20% as the test set, and
cross-validates the whole preprocessing/model Pipeline on the development set. It prints:

- Per-fold training and validation scores for the selection metric, their gaps, and mean ± sample standard deviation for all eight metrics.
- When tuning is enabled: nested CV scores, the best hyperparameters and top trials,
  and an optimism check comparing inner and outer scores.
- A classification report using out-of-fold predictions for all development rows.
- A false-positive-rate-by-race comparison with COMPAS using those same predictions.
- A confusion matrix at probability threshold 0.5 and a scoreboard in `results/runs.csv`, including the dummy floor and untuned score for each run.

With tuning enabled, classification and fairness use the nested outer-fold
predictions. The final recipe is selected by a separate search on all development
rows before refitting.

The recipe is then refitted on all development rows. The locked test set is not
scored during this workflow. Reports and configuration are saved to timestamped
files in `results/`; compare candidates using the same development folds.
`results/` is created automatically the first time you run the pipeline.
The scoreboard CSVs are included in version control; generated run reports
remain ignored (see `.gitignore`).

You're free to improve on this structure or restructure it entirely -- what matters is that your project stays runnable end-to-end with a single command, and that each piece (data, preprocessing, model, evaluation) stays easy to find and change independently.

## Dataset

See `data/README.md`.

### Cleaning configuration

`diagnostics` in `config.yaml` controls placeholder tokens, numeric conversion,
validity bounds, category mappings, ID deduplication, and redundant columns.
Cleaning copies the input and runs before preprocessing. Invalid values become
missing; cleaning preserves rows. Duplicate removal runs separately on training data
before the dev/test split. Numeric and categorical missing values are imputed inside
the model Pipeline, using only development rows.
Saved reports include the full configuration so the cleaning settings are recorded.

Run the pipeline with `python main.py` and review the saved report in `results/`, as before.

### Preprocessing configuration

`test_set` fixes the held-out fraction and seed. `preprocessing` selects numeric and
categorical features, MNAR indicator sources, imputation rules, encoder and scaler.
The default recipe uses target encoding with five-fold internal cross-fitting and
robust scaling. `TargetEncoder(cv=5, shuffle=True, random_state=42)` keeps the
notebook's stratified binary cross-fitting behavior with scikit-learn 1.3+.
Available encoders: `onehot`, `ordinal`, `count`, `target`; scalers: `none`,
`standard`, `minmax`, `robust`. Missing COMPAS scores are excluded from COMPAS FPR
comparisons rather than treated as high risk.

`cv` configures stratified cross-validation (`n_splits`, `shuffle`, `random_state`,
`metrics`, `selection_metric`, `n_jobs`). Each fold fits its own preprocessing and model; out-of-fold
probabilities come from those same fits. `main.py` then refits on all development
rows, leaving the locked test set for a later final assessment.
Use `model.params: {strategy: "most_frequent"}` for the dummy baseline, or
`{random_state: 42}` as initial parameters for a tree/random forest.

Run regression checks with `python -m unittest discover -s tests`.

### Feature selection configuration

`feature_selection.enabled` adds a `VoteSelector` between preprocessing and the
model. Random forest and gradient boosting vote for features with above-average
importance; L1 logistic regression votes for nonzero coefficients. `min_votes`
(1–3, default 2) controls how many votes keep a feature. Selection is fitted only
on each fold's training rows. When tuning is enabled, `select__min_votes` joins
the model search space inside nested CV.

Each run uses a temporary cache for preprocessing and selection, automatically
removed when the run finishes. The final kept features are printed and saved in
the report; the scoreboard records whether selection was enabled and its final
`min_votes` value.

### Model evaluation

Run `python compare_feature_selection.py` to compare tuned XGBoost with and
without feature selection. Both runs use the configured trial budget (30), the
same five outer folds, five inner folds and seed 42. The script leaves
`config.yaml` unchanged and excludes the locked test set. Each run is added to
`results/runs.csv`; comparison artifacts go to `results/week8/`.

`src.evaluate.corrected_paired_test(a, b, test_train_ratio=1/4)` compares paired
outer-fold ROC-AUC scores, with positive differences favouring `a`. It uses the
course notebook's two-sided Nadeau–Bengio corrected t-test: the variance of the
paired differences is multiplied by `1/k + n_validation/n_training`, with
`k - 1` degrees of freedom. This accounts approximately for overlapping training
sets ([original paper](https://papers.nips.cc/paper/1661-inference-for-the-generalization-error.pdf)).
A p-value above 0.05 does not establish equal performance; five folds give limited
evidence about small differences.
