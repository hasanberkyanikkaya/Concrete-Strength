# Concrete Compressive Strength Prediction with ANNs

Predicting concrete compressive strength (MPa) from mix design and curing age
(UCI Concrete Compressive Strength dataset, I-Cheng Yeh, 1998).

## Main results
Test error over 20 mix-grouped splits (mean ± SD), re-tuned on each split:

| Model | RMSE (MPa) | MAE (MPa) | R² |
|---|---|---|---|
| Random Forest | 5.45 ± 0.78 | 3.92 ± 0.54 | 0.88 ± 0.03 |
| MLP-C | 5.75 ± 0.85 | 4.17 ± 0.60 | 0.87 ± 0.03 |
| SVR (RBF) | 5.81 ± 0.81 | 4.17 ± 0.56 | 0.87 ± 0.03 |
| MLP-B | 5.94 ± 0.87 | 4.24 ± 0.55 | 0.86 ± 0.04 |
| MLP-A | 6.55 ± 0.96 | 4.86 ± 0.63 | 0.83 ± 0.05 |
| Linear Regression | 7.39 ± 0.60 | 5.70 ± 0.44 | 0.79 ± 0.03 |

- MLP-B has a lower RMSE than MLP-A in 19 of 20 splits. No MLP beats Random Forest on average.
- None of the six paired differences is significant with the corrected t-test after Holm
  adjustment. Some are with the Wilcoxon test, which treats the splits as independent.
- All models underpredict above 60 MPa, and MAPE is highest at 1-3 days.
- Full tables: [`results/summary.md`](results/summary.md).

## Structure
```
data/raw/Concrete_Data.xls   UCI dataset (1,030 rows, 8 inputs, 1 output)
src/config.py                paths, columns, split, seeds, hyperparameter grids
src/data.py                  cleaning, mix ID, features, grouped split, scaling
src/models.py                LR, RF, SVR, MLP-A/B/C (PyTorch), validation tuning
src/evaluate.py              RMSE / MAE / R², age & strength breakdowns
src/plotting.py              all figures
run_experiment.py            end-to-end pipeline
extra_experiments.py         optional: random vs. grouped split, XGBoost (no results included)
colab/                       notebook version of the extra experiments
results/                     tables, summary.md, figures/ (generated)
```

## Method
- Exact duplicates removed; IQR outliers reported but kept (physically plausible).
- `mix_id` = identical 7-component proportions. 70/15/15 split **grouped by mix**,
  so the same mix never appears at different ages in different subsets.
- Features: 7 components + `log(age)` + water/cement + water/binder;
  StandardScaler fitted on training data only.
- Models: Linear Regression (reference), Random Forest, SVR (RBF),
  MLP-A (32), MLP-B (128-64-32), MLP-C (MLP-B + dropout + L2).
  ANNs: ReLU, linear output, MSE, Adam, early stopping on validation loss.
- Hyperparameters chosen on validation RMSE; **test set evaluated once**.
- Robustness: the whole protocol (grouped split → tuning on that split's validation
  set → test) is repeated on 20 seeds, so no split's test mixes influence its model
  choice; mean ± std reported.
- Model comparison: paired split-wise RMSE differences with the corrected resampled
  t-test (Nadeau & Bengio, 2003) and Wilcoxon signed-rank test, Holm-adjusted.
- Error analysis by curing age (1-3, 7, 14-28, 56-100, 120-365 d) and actual strength
  range (RMSE, MAE, bias, MAPE), on the main test set and pooled over all 20 splits.

## Training settings
All values are set in `src/config.py`.

| Model | Fixed | Tuned on validation RMSE | Settings tried |
|---|---|---|---|
| MLP-A (385 weights), MLP-B (11,777) | ReLU, MSE, Adam, max 2,000 epochs, early stopping (patience 50, best weights restored) | learning rate {0.001, 0.003}, batch size {16, 32} | 4 each |
| MLP-C (11,777 weights) | as MLP-B, with its best learning rate and batch size | dropout {0.1, 0.2}, L2 {0.0001, 0.001} | 4 |
| Random Forest | 300 trees | max depth {none, 10, 20}, min samples per leaf {1, 2, 4}, max features {1.0, 0.5, sqrt} | 27 |
| SVR (RBF) | | C {10, 30, 100, 300}, gamma {scale, 0.05, 0.1, 0.3}, epsilon {0.5, 1, 2} | 48 |
| Linear Regression | | none | 1 |

The MLPs were tuned over fewer settings than Random Forest and SVR, so a wider search
might improve them. Main split seed: 42; all 20 seeds are listed in `REPEAT_SEEDS`.

## Run
```
python -m pip install --user -r requirements.txt
python run_experiment.py --fast   # smoke test
python run_experiment.py          # full run
```
The full run took about 22 minutes on CPU; `--no-repeats` skips the 20-split study.
Both commands overwrite the files in `results/`.
Tested with Python 3.15 + PyTorch (CPU).

## Outputs (in `results/`)
`test_results.csv`, `best_params.json`, `tuning_<model>.csv`, `errors_by_age_group.csv`,
`errors_by_strength_group.csv`, `worst_test_cases.csv`,
`errors_inside_vs_outside_train_range.csv`, `repeated_splits_summary.csv`,
`repeated_splits_raw.csv`, `repeated_best_params.csv`, `repeated_test_predictions.csv`,
`paired_comparisons.csv`, `repeated_errors_by_age_group.csv`,
`repeated_errors_by_strength_group.csv`, `summary.md`, and `figures/*.png`.

## External resources and references
**Dataset**
- Yeh, I-C. (1998). Concrete Compressive Strength [Dataset]. UCI Machine Learning
  Repository. https://doi.org/10.24432/C5PK67 —
  https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
- Yeh, I-C. (1998). Modeling of strength of high performance concrete using artificial
  neural networks. *Cement and Concrete Research*, 28(12), 1797-1808.
  (Required citation for reuse of the dataset.)

**Libraries** (versions in `requirements.txt`)
- PyTorch — Paszke et al. (2019), *PyTorch: An imperative style, high-performance deep
  learning library*, NeurIPS 32.
- scikit-learn — Pedregosa et al. (2011), *Scikit-learn: Machine learning in Python*,
  JMLR 12, 2825-2830.
- NumPy, pandas, Matplotlib, xlrd.

**Methods**
- Adam optimizer — Kingma & Ba (2015), *Adam: A method for stochastic optimization*, ICLR.
- Dropout — Srivastava et al. (2014), JMLR 15, 1929-1958.
- Random Forest — Breiman (2001), *Machine Learning*, 45, 5-32.
- SVR — Drucker et al. (1997), NeurIPS 9; Smola & Schölkopf (2004), *Statistics and
  Computing*, 14, 199-222.
- Corrected resampled t-test — Nadeau & Bengio (2003), *Inference for the generalization
  error*, Machine Learning, 52, 239-281.
- Holm (1979), *A simple sequentially rejective multiple test procedure*, Scandinavian
  Journal of Statistics, 6, 65-70.

**Reused resources / tools**
- No code was copied from external projects.
- AI assistance: code was developed with the help of an AI coding assistant
  (Claude Code, Anthropic).

## Citation
I-Cheng Yeh, "Modeling of strength of high performance concrete using artificial
neural networks," Cement and Concrete Research, 28(12), 1797-1808 (1998).
