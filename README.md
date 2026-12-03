# Tata Play Subscriber Retention & Support Copilot

## Overview

This educational project uses synthetic Tata Play subscriber, recharge, ticket, and policy data to demonstrate SQL analytics, churn prediction, customer segmentation, spend estimation, retention prioritization, and support-assistant workflows.

The project is implemented with Python, pandas, scikit-learn, SQLite, ChromaDB, Sentence Transformers, and a deterministic offline mock LLM. Generated result files are kept in `outputs/`.

## Reproduce

Run commands from the repository root in Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python generate_data.py
python src/part_a.py
python src/create_database.py
python src/run_sql.py

python src/part_b.py
python src/split_data.py
python src/train_models.py
python src/optimize_threshold.py
python src/evaluate_model.py

python src/part_c.py
python src/part_c_profile.py
python src/part_c_spend.py
python src/part_c_priority.py
python src/test_llm_client.py
python -m src.copilot
```

On a clean clone, `python src/create_database.py` creates `data/tataplay.db` from the cleaned CSV files. Running `python -m src.copilot` uses `PolicyRAG.retrieve`; if the Chroma collection is missing, it ingests `data/policies/` and creates the persistent index. Neither generated database internals nor Chroma files need to be committed. The checked-in `outputs/` files are the results currently present in this project; re-running the pipeline may replace them.

## Part A

`src/part_a.py` prepares the generated raw data and `src/run_sql.py` runs the queries in `sql/queries.sql` against the SQLite database.

- Raw subscriber rows: 2,415; cleaned subscriber rows: 2,400.
- Raw recharge rows: 13,055; cleaned recharge rows: 12,985.
- The cleaned data contains 6 plans.
- The database results report 11,442 successful recharges and ₹6,457,573 in successful recharge revenue.

## Part B

The churn workflow creates shared model features, trains Logistic Regression and Random Forest models, selects a threshold using business costs, and evaluates the chosen model.

Validation ROC-AUC was 0.8461 for Random Forest and 0.8339 for Logistic Regression. The selected Random Forest threshold is 0.45, with validation cost ₹52,500.

At that threshold, the saved test results report accuracy 0.7646, precision 0.4716, recall 0.8058, F1 0.5950, ROC-AUC 0.8593, and business cost ₹51,900. The model and score artifacts are in `outputs/`.

## Part C

The project assigns subscribers to four K-Means segments: At-Risk (784), Casual Viewers (593), Loyal Viewers (543), and Premium (480).

For next-cycle spend prediction, the saved Lasso results report test R² 0.9930, MAE ₹20.11, and RMSE ₹24.65. Retention prioritization ranks 15 subscribers; their combined predicted revenue-at-risk is ₹11,669.64.

## Part D

The support components classify tickets, extract structured ticket fields with validation, retrieve policy passages from `data/policies/`, and generate policy-grounded retention briefs. `src/llm_client.py` uses the supplied deterministic offline `mock_llm.py`; it does not call a hosted LLM.

The current `outputs/retention_briefs.jsonl` contains 15 records. All are in the High risk band: 7 recommend a loyalty discount, 5 a free add-on pack, and 3 an auto-renew setup call.

## Limitations and Next Steps

- The data is synthetic and uses a single historical observation window; results are not evidence of production performance.
- Model evaluation uses a held-out split from the same generated dataset. Validate with real, time-separated data and monitor drift.
- The LLM is a deterministic mock, and policy retrieval is evaluated against a small local policy set.
- The retention output covers only the 15 subscribers in the current priority list. Production use would require fuller offer eligibility checks, human review, audit logging, and campaign-outcome evaluation.

This is an educational prototype using synthetic data, not a connection to Tata Play production systems.