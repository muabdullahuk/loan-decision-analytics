# Recorded lending decisions

## What the scores mean

The classification target is a recorded decline. A score estimates how closely an application resembles historical declines under this dataset's decision process. No repayment or default outcome was observed. Do not use the scores to approve credit, set limits or assess an individual.

## Inputs and exclusions

| Fields | Treatment |
| --- | --- |
| income, employment_length, loan_amount, credit_history_length | Coerce to numeric. Treat negatives, infinities and employment over 80 years as missing. |
| home_ownership, loan_intent, payment_default_on_file | Standardise strings, then encode categories using training data. |
| loan_approval_status | Approved or accept maps to 0. Declined or reject maps to 1. Unknown non-missing values stop the run. |
| max_loan_amount(allowed) | Regression target for positive finite amounts among approvals only. |

The CLI selects these nine columns. Account identifiers, demographic attributes and downstream pricing are excluded. Proxy discrimination remains possible.

## Reading the evidence

The split separates matching predictor profiles. It cannot identify repeat borrowers with different profiles. The calibration chart sorts each model's scores separately and compares the average prediction with the observed fraction of declines in ten nearly equal groups. Ties follow input order. Points above the diagonal indicate underprediction. The highest groups need not contain the same applications.

The amount model is conditional on historical selection. It cannot estimate suitable limits for declined applicants. Errors are reported in the source units. No currency conversion is assumed.

Before any operational use, obtain consent and data governance review, independently validate later cohorts, check subgroup errors, and collect repayment outcomes for any risk study.
