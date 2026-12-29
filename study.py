"""Retrospective agreement with recorded decisions. Never use to decide applications."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, mean_absolute_error, median_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ['income', 'employment_length', 'loan_amount', 'credit_history_length']
CAT = ['home_ownership', 'loan_intent', 'payment_default_on_file']
LABEL = 'loan_approval_status'
LIMIT = 'max_loan_amount(allowed)'


def prepare(raw):
    """Normalise decisions, isolate identifiers and reject unknown target codes."""
    labels = raw[LABEL].str.strip().str.lower()
    y = labels.map({'approved': 0, 'accept': 0, 'declined': 1, 'reject': 1})
    if (labels.notna() & y.isna()).any():
        raise ValueError('Unrecognised outcome')
    x = raw[NUM + CAT].copy()
    for col in NUM:
        x[col] = pd.to_numeric(x[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        x.loc[x[col] < 0, col] = np.nan
    x.loc[x.employment_length > 80, 'employment_length'] = np.nan
    for col in CAT:
        x[col] = x[col].str.strip().str.upper().replace({'YES': 'Y', 'NO': 'N'})
    # Keep identical feature vectors together, even when record IDs differ.
    groups = pd.util.hash_pandas_object(x, index=False)
    ok = y.notna()
    return x[ok], y[ok].astype(int), groups[ok], raw.loc[ok, LIMIT]


def preprocessing():
    numeric = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    categorical = make_pipeline(SimpleImputer(strategy='most_frequent'),
                                OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    return ColumnTransformer([('numeric', numeric, NUM), ('category', categorical, CAT)])


def evaluate(raw, diagnostics=None):
    x, y, groups, amounts = prepare(raw)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
                       .split(x, y, groups))
    if set(groups.iloc[train]) & set(groups.iloc[test]):
        raise RuntimeError('Overlapping profiles')
    report = {'input': len(raw), 'train': len(train), 'holdout': len(test),
              'test_declines': int(y.iloc[test].sum()), 'classification': {}}
    models = {'constant': None, 'logistic': LogisticRegression(max_iter=500),
              'boosting': HistGradientBoostingClassifier(max_iter=80, early_stopping=False,
                                                          random_state=42)}
    for name, model in models.items():
        if model is None:
            prob = np.full(len(test), y.iloc[train].mean())
        else:
            fit = make_pipeline(preprocessing(), model).fit(x.iloc[train], y.iloc[train])
            prob = fit.predict_proba(x.iloc[test])[:, 1]
        truth = y.iloc[test]
        if diagnostics is not None and model is not None:
            # Equal-frequency groups ordered by estimated decline probability.
            groups = np.array_split(np.argsort(prob, kind="stable"), 10)
            diagnostics[name] = [
                dict(n=len(g), predicted=round(float(prob[g].mean()), 6),
                     observed=round(float(truth.iloc[g].mean()), 6))
                for g in groups if len(g)
            ]
        report['classification'][name] = {
            'roc_auc': round(float(roc_auc_score(truth, prob)), 5),
            'average_precision': round(float(average_precision_score(truth, prob)), 5),
            'brier': round(float(brier_score_loss(truth, prob)), 5)}
    # Conditional reconstruction of amounts in historically approved cases.
    mask = (y.eq(0) & amounts.gt(0) & np.isfinite(amounts)).to_numpy()
    a, b = train[mask[train]], test[mask[test]]
    reg = make_pipeline(preprocessing(), HistGradientBoostingRegressor(
        loss='absolute_error', max_iter=80, early_stopping=False, random_state=42))
    reg.fit(x.iloc[a], amounts.iloc[a])
    report['amounts'] = {'train':len(a), 'test':len(b)}
    for name, pred in [('median', np.full(len(b), amounts.iloc[a].median())),
                       ('boosting', reg.predict(x.iloc[b]))]:
        report['amounts'][name] = {
            'mae':round(float(mean_absolute_error(amounts.iloc[b], pred)), 2),
            'median_absolute_error':round(float(median_absolute_error(amounts.iloc[b], pred)), 2)}
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', type=Path)
    fields = NUM + CAT + [LABEL, LIMIT]
    print(json.dumps(evaluate(pd.read_csv(parser.parse_args().csv, usecols=fields)), indent=2))
