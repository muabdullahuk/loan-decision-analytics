# Loan decision analytics

![Recorded decisions across ten score groups](figure.svg)

**Can a model reproduce recorded lending decisions from application information alone?** This retrospective study compares two classifiers, then estimates the recorded amount among approved cases. The target describes a past decision. There are no observed repayment outcomes here.

## Results

On 11,724 held-out applications, 1,689 were labelled as declines. A constant score would yield average precision of 0.144. Boosting increased it to 0.740.

| Model | ROC AUC ↑ | Average precision ↑ | Brier loss ↓ |
|---|---:|---:|---:|
| Training prevalence | 0.500 | 0.144 | 0.123 |
| Logistic regression | 0.841 | 0.554 | 0.090 |
| Histogram gradient boosting | 0.912 | 0.740 | 0.066 |

Among 10,033 held-out approvals with positive finite amounts, boosting reduced median absolute error from 23,611 to 2,745 source units. The large gap between mean and median errors suggests inspecting the tails before interpreting the estimates. See [full precision results](results.json) and [implementation](study.py).

## Design choices

1. Start from 58,645 rows. Exclude one missing decision. Normalise whitespace, case and approval synonyms. Fail on unknown outcomes.
2. Restrict inputs to income, employment history, requested amount, credit history length, ownership, purpose and prior default flag. Exclude account and sort codes, demographics, rates and downstream decisions. Removing attributes alone cannot eliminate proxy effects.
3. Split unique predictor profiles once with seed 42. Fit imputation, scaling and one-hot encoding on 46,920 training rows only. The preprocessing treats negative numeric values and employment exceeding 80 years as missing.
4. Use fixed model settings. Fit amount models only on the eligible training subset. The comparator always predicts its median.

## Score calibration

In the highest-scoring tenth of the boosting holdout, the mean prediction was 76.94% and 80.03% were recorded declines. The difference matters even with strong ranking performance. See the [model card](MODEL_CARD.md) for inputs, selection effects and intended use.

The chart can be regenerated without private records. Install the optional plotting dependency with `python -m pip install matplotlib==3.10.8` and run `python figure.py` from the repository root.

With the original input, replace `study.py` in the run command below with `diagnose.py` to reproduce [the supplementary results](diagnostics.json). The script checks the main metrics before printing the aggregates.

## Check calibration without applicant data

In the highest boosting score group, the mean predicted decline rate was 76.94% and the recorded rate was 80.03% across 1,172 applications. The 3.09 percentage point gap illustrates why a ranking score alone cannot establish probability accuracy.

Use the [saved score groups](diagnostics.json) to check the arithmetic. The [test fixture](test_study.py) generates fictional applications and checks that applicant identifiers and the approved amount stay outside the predictor set.

## Reproduce

Use Python 3.11 or 3.12 from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python study.py /path/to/loan_applications_data.csv
```

The private coursework file stays outside Git. The schema is defined by NUM, CAT, LABEL and LIMIT in study.py. Tests run a synthetic fixture through both tasks without it.

## Limits

This split cannot verify applicant identity, future performance or generalisation to other lenders. Historical decisions can encode unequal treatment. The conditional amount exercise has selection bias. No causal effect, default risk, lending rule or production suitability is inferred. A later assessment would require prospective validation and outcome data.

Independent portfolio reconstruction from university coursework.
