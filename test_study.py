import unittest
import numpy as np
import pandas as pd
from study import prepare, evaluate, LABEL, LIMIT


def sample():
    i = np.arange(180)
    return pd.DataFrame(dict(income=i+5000, employment_length=i%10, loan_amount=i*10,
                             credit_history_length=i%17, home_ownership='rent',
                             loan_intent='education', payment_default_on_file='NO',
                             sensitive_id=i, **{LABEL:np.where(i%3,'Accept ','DECLINED'),
                                                LIMIT:10000+i}))


class Study(unittest.TestCase):
    def test_invariants(self):
        raw = sample()
        raw.loc[1,'employment_length'] = 150
        raw.loc[0,LABEL] = None
        x,y,_,_ = prepare(raw)
        self.assertTrue(pd.isna(x.loc[1,'employment_length']))
        self.assertEqual(len(y),179)
        self.assertEqual(y.loc[3],1)
        self.assertTrue({LABEL,LIMIT,'sensitive_id'}.isdisjoint(x))

    def test_unknown(self):
        raw = sample()
        raw.loc[1,LABEL] = 'deferred'
        with self.assertRaises(ValueError):
            prepare(raw)

    def test_group_invariance(self):
        raw = sample()
        twin = raw.iloc[[0]].copy()
        twin[LABEL] = 'Accept'
        twin[LIMIT] = 12
        groups = prepare(pd.concat([raw,twin], ignore_index=True))[2]
        self.assertEqual(groups.iloc[0],groups.iloc[-1])

    def test_pipeline(self):
        metrics = evaluate(sample())
        self.assertEqual(metrics['holdout'],36)
        self.assertEqual(metrics['classification']['constant']['roc_auc'],.5)
        self.assertLess(metrics['amounts']['test'],36)
