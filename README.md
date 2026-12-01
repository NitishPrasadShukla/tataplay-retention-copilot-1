# Tata Play Subscriber Retention & Support Copilot

An end-to-end analytics and AI-assisted customer support project built
with Python, SQL, machine learning, retrieval-augmented generation
(RAG), and a lightweight LLM interface.

The project analyzes subscriber and recharge data, predicts churn,
estimates revenue at risk, prioritizes subscribers for retention, and
generates policy-grounded retention briefs. It also includes
support-ticket classification, ticket-field extraction, and policy
question answering components.

> **Project status:** Core pipeline and Retention Copilot executed
> successfully. The latest run generated and validated 15 retention
> briefs.

------------------------------------------------------------------------

## Table of Contents

1.  [Project Objectives](#project-objectives)
2.  [Technology Stack](#technology-stack)
3.  [Repository Structure](#repository-structure)
4.  [End-to-End Workflow](#end-to-end-workflow)
5.  [Part A --- Data Preparation and SQL
    Analytics](#part-a--data-preparation-and-sql-analytics)
6.  [Part B --- Churn Prediction](#part-b--churn-prediction)
7.  [Part C --- Segmentation, Spend Prediction and Retention
    Prioritization](#part-c--segmentation-spend-prediction-and-retention-prioritization)
8.  [Part D --- Support Copilot
    Components](#part-d--support-copilot-components)
9.  [Part E --- Retention Copilot](#part-e--retention-copilot)
10. [Key Results](#key-results)
11. [How to Run](#how-to-run)
12. [Limitations](#limitations)
13. [Future Improvements](#future-improvements)

------------------------------------------------------------------------

## Project Objectives

The project was designed to demonstrate how subscriber analytics and
AI-assisted workflows can support customer retention and service
operations.

The main objectives are to:

-   Clean and validate subscriber, recharge, and plan data.
-   Store structured data in SQLite and answer business questions using
    SQL.
-   Build and evaluate churn prediction models.
-   Select a churn threshold using business costs for false positives
    and false negatives.
-   Segment subscribers based on usage and customer characteristics.
-   Estimate next-cycle recharge value and calculate revenue at risk.
-   Rank high-priority subscribers for retention intervention.
-   Classify support tickets and extract useful ticket information.
-   Retrieve relevant policy information and generate policy-grounded
    retention briefs.

------------------------------------------------------------------------

## Technology Stack

  Area                Tools
  ------------------- --------------------------------------------
  Programming         Python 3.11
  Data processing     pandas, NumPy
  Database            SQLite
  Querying            SQL
  Machine learning    scikit-learn
  Model persistence   joblib
  Embeddings          Sentence Transformers (`all-MiniLM-L6-v2`)
  Vector database     ChromaDB
  LLM interface       Local mock LLM client for offline testing
  Validation          Pydantic
  Environment         Windows, PowerShell, virtual environment

All components were developed using free/open-source libraries. The
Retention Copilot was tested using the project's offline mock LLM
interface; it does not require a paid LLM API for the demonstrated run.

------------------------------------------------------------------------

## Repository Structure

``` text
tataplay-retention-copilot/
│
├── data/
│   ├── raw/                      # Generated/source datasets
│   ├── clean/                     # Cleaned datasets and model features
│   │   └── splits/                # Train, validation and test splits
│   ├── policies/                  # Customer support and retention policies
│   ├── tataplay.db                 # SQLite database
│   └── chroma_db/                  # Persistent policy vector database
│
├── outputs/
│   ├── validation_scores.csv
│   ├── trained_models.joblib
│   ├── threshold_analysis.csv
│   ├── selected_threshold.json
│   ├── test_scores.csv
│   ├── churn_model.joblib
│   ├── kmeans_scores.csv
│   ├── segments.csv
│   ├── spend_model_results.csv
│   ├── ridge_spend_model.joblib
│   ├── retention_priority.csv
│   └── retention_briefs.jsonl
│
├── sql/
│   └── queries.sql
│
├── src/
│   ├── inspect_data.py
│   ├── part_a.py
│   ├── create_database.py
│   ├── run_sql.py
│   ├── part_b.py
│   ├── features.py
│   ├── split_data.py
│   ├── train_models.py
│   ├── optimize_threshold.py
│   ├── evaluate_model.py
│   ├── part_c.py
│   ├── part_c_profile.py
│   ├── part_c_spend.py
│   ├── part_c_priority.py
│   ├── llm_client.py
│   ├── test_llm_client.py
│   ├── ticket_classifier.py
│   ├── ticket_extractor.py
│   ├── policy_rag.py
│   └── copilot.py
│
├── generate_data.py
├── mock_llm.py
├── requirements.txt
└── README.md
```

*The structure above summarizes the main project files. Generated data
and model artifacts are created by running the corresponding scripts.*

------------------------------------------------------------------------

## End-to-End Workflow

``` text
Raw Subscriber, Recharge and Plan Data
                  |
                  v
       Part A: Data Cleaning
          + SQLite + SQL
                  |
                  v
       Part B: Feature Engineering
          + Churn Modelling
          + Threshold Optimization
                  |
                  v
       Part C: Customer Segmentation
          + Spend Prediction
          + Revenue-at-Risk Ranking
                  |
                  v
       Part D: Support Copilot
          + Ticket Classification
          + Ticket Extraction
          + Policy Retrieval
                  |
                  v
       Part E: Retention Copilot
          + Subscriber Re-scoring
          + Policy-grounded Brief
          + Pydantic Validation
                  |
                  v
       outputs/retention_briefs.jsonl
```

------------------------------------------------------------------------

## Part A --- Data Preparation and SQL Analytics

### Data generation and cleaning

The project dataset contains subscriber records, recharge transactions,
support-ticket examples, and policy documents.

The cleaning pipeline handles:

-   Duplicate subscriber records.
-   Recharge transactions linked to unknown subscriber IDs.
-   Invalid or missing recharge amounts.
-   Standardization of categorical fields.
-   Missing values retained where appropriate for downstream feature
    handling.

### Cleaning summary

  Metric                                       Result
  ------------------------------------------ --------
  Original subscriber rows                      2,415
  Clean subscriber rows                         2,400
  Original recharge rows                       13,055
  Clean recharge rows                          12,985
  Duplicate subscribers removed                    15
  Unknown-subscriber recharge rows removed         10
  Invalid recharge amounts reconstructed          364
  Plans                                             6

### SQLite database

The cleaned data is stored in `data/tataplay.db`.

  Table             Rows
  ------------- --------
  subscribers      2,400
  recharges       12,985
  plans                6

SQL analysis includes:

-   Revenue by plan.
-   Subscribers with no successful recharge.
-   Subscriber tenure ranking within each city.
-   Running successful-recharge totals for an individual subscriber.

There were 11,442 successful recharges, generating approximately
**₹6,457,573** in successful recharge revenue.

------------------------------------------------------------------------

## Part B --- Churn Prediction

### Feature engineering

A shared feature-building module (`src/features.py`) is used so that
training and subscriber re-scoring use consistent feature definitions.

The feature set includes:

**Numeric features**

-   `tenure_months`
-   `age`
-   `add_on_count`
-   `monthly_recharge_inr`
-   `hours_watched_per_week`
-   `hd_hours_per_week`
-   `sports_hours_per_week`
-   `channels_watched`
-   `support_calls_90d`
-   `n_success_6m`
-   `n_failed_6m`
-   `recency_days`

**Categorical features**

-   `city`
-   `plan_id`
-   `payment_mode`
-   `auto_renew`

Recharge activity is calculated using a six-month window ending on **31
March 2026**. Leakage-prone fields such as closure-request logging and
next-cycle recharge value are excluded from churn model inputs.

### Model development

Two models were evaluated:

-   Logistic Regression
-   Random Forest

The Random Forest model achieved the stronger validation ROC-AUC and was
selected for the final churn model.

### Validation performance

  Metric        Random Forest   Logistic Regression
  ----------- --------------- ---------------------
  Accuracy             0.7875                0.7271
  Precision            0.5033                0.4255
  Recall               0.7476                0.7767
  F1-score             0.6016                0.5498
  ROC-AUC              0.8461                0.8339

### Business-cost threshold optimization

The project assigns different costs to the two types of prediction
errors:

-   False negative: ₹1,200
-   False positive: ₹300

The selected Random Forest threshold was **0.45**, with validation cost
of **₹52,500**.

### Test-set performance

At the selected threshold of 0.45:

  Metric               Result
  ----------------- ---------
  Accuracy             0.7646
  Precision            0.4716
  Recall               0.8058
  F1-score             0.5950
  ROC-AUC              0.8593
  True negatives          284
  False positives          93
  False negatives          20
  True positives           83
  Business cost       ₹51,900

The trained model is saved as `outputs/churn_model.joblib`.

------------------------------------------------------------------------

## Part C --- Segmentation, Spend Prediction and Retention Prioritization

### Customer segmentation

K-Means clustering was evaluated for cluster counts from 2 to 8. Four
clusters were selected for customer profiling.

  ---------------------------------------------------------------------------
  Segment     Subscribers  Avg. tenure  Avg. weekly Avg. monthly     Observed
                              (months)      viewing recharge (₹)   churn rate
                                              hours              
  --------- ------------- ------------ ------------ ------------ ------------
  Casual              593        23.58         7.08       301.33       22.43%
  Viewers                                                        

  Loyal               543        34.16        22.24       559.73       13.44%
  Viewers                                                        

  Premium             480        34.20        33.64       942.32       10.62%

  At-Risk             784         6.32        14.85       513.51       32.78%
  ---------------------------------------------------------------------------

The segment profiles help distinguish high-value long-tenure subscribers
from newer subscribers who may need additional engagement.

### Next-cycle spend prediction

Spend models were evaluated on subscribers with a non-churn outcome for
the spend modelling task. Lasso achieved the strongest reported result:

  Metric                   Lasso
  --------------------- --------
  Selected alpha             0.1
  Cross-validation R²     0.9941
  Test R²                 0.9930
  Test MAE                ₹20.11
  Test RMSE               ₹24.65

Ridge regression with alpha 30 was also considered for coefficient
stability.

### Retention prioritization

The priority score combines churn probability with predicted next-cycle
recharge value:

`revenue_at_risk = churn_probability × predicted_next_recharge`

The top 15 subscribers were selected for retention attention and saved
to `outputs/retention_priority.csv`.

The combined predicted revenue-at-risk value for this top-15 list was
approximately **₹11,669.64**.

------------------------------------------------------------------------

## Part D --- Support Copilot Components

The support workflow contains three main components.

### 1. Ticket classification

`src/ticket_classifier.py` classifies incoming support-ticket text into
relevant support categories using the project's LLM client interface.

### 2. Ticket-field extraction

`src/ticket_extractor.py` extracts structured information from ticket
text to make support requests easier to review and process.

### 3. Policy retrieval

`src/policy_rag.py` ingests the policy text files, splits policy
documents into sentence-level chunks, creates embeddings using Sentence
Transformers, and stores the chunks in ChromaDB.

At query time, relevant policy chunks can be retrieved and passed to the
assistant as context.

The policy collection uses the local `all-MiniLM-L6-v2` embedding model
and persistent storage under `data/chroma_db/`.

------------------------------------------------------------------------

## Part E --- Retention Copilot

The Retention Copilot combines subscriber analytics, the churn model,
customer segments, policy retrieval, and structured output validation.

### Processing workflow

For each subscriber in `outputs/retention_priority.csv`, the Copilot:

1.  Reads the subscriber ID and churn probability from the priority
    list.
2.  Retrieves tenure and recharge activity from SQLite.
3.  Uses the shared feature-building function to construct the model
    input.
4.  Re-scores the subscriber with the saved churn model.
5.  Checks that the re-scored probability agrees with the priority-file
    probability to four decimal places.
6.  Assigns a risk band:
    -   High: probability ≥ 0.40
    -   Medium: probability ≥ 0.20 and \< 0.40
    -   Low: probability \< 0.20
7.  Reads the subscriber's segment from `outputs/segments.csv`.
8.  Retrieves the top three relevant retention-policy chunks.
9.  Sends subscriber facts and retrieved policy context to the LLM
    client.
10. Parses and validates the returned brief using Pydantic.
11. Checks subscriber ID, risk band, policy source, and recommended
    action against the applicable policy rule.
12. Writes each validated result to a JSON Lines output file.

### Policy-based retention actions

The current retention policy logic distinguishes the following cases:

  -----------------------------------------------------------------------
  Condition                           Recommended action
  ----------------------------------- -----------------------------------
  High risk and 3 or more failed      Auto-renew setup call and 7-day
  recharges in six months             grace extension

  High risk, fewer than 3 failed      15% loyalty discount on the next
  recharges, and tenure of at least   three recharges
  12 months                           

  High risk, fewer than 3 failed      Free add-on pack for 2 months
  recharges, and tenure below 12      
  months                              

  Medium or Low risk                  No retention offer; continue
                                      monitoring
  -----------------------------------------------------------------------

The policy also states that only one retention offer can be active at a
time, offers cannot be combined with coupons, and recent offer
acceptance affects eligibility. These are policy constraints that should
be considered in a production implementation.

### Latest execution results

The latest successful run processed all 15 subscribers.

  Validation metric                                  Result
  ------------------------------- -------------------------
  Subscribers processed                                  15
  Validated briefs                                       15
  Output records                                         15
  Probability consistency check     Passed during execution
  Pydantic validation                                Passed

**Risk-band distribution in the current run**

  Risk band     Count
  ----------- -------
  High             15
  Medium            0
  Low               0

**Recommended actions in the current run**

  Recommended action        Count
  ----------------------- -------
  Loyalty discount              7
  Auto-renew setup call         3
  Free add-on pack              5
  No retention offer            0

The actual distribution is reported as generated by the current dataset
and model outputs. It is not adjusted to match a reference distribution.

### Output

The Copilot writes one JSON object per subscriber to:

``` text
outputs/retention_briefs.jsonl
```

The file was verified to contain **15 lines** after the successful run.

------------------------------------------------------------------------

## Key Results

-   Cleaned 2,400 subscriber records and 12,985 recharge records.
-   Created a SQLite database for structured analytics.
-   Evaluated Logistic Regression and Random Forest churn models.
-   Selected a business-cost-based Random Forest threshold of 0.45.
-   Achieved test ROC-AUC of approximately 0.8593.
-   Created four customer segments using K-Means.
-   Built next-cycle spend prediction and revenue-at-risk
    prioritization.
-   Selected 15 subscribers for retention attention.
-   Built policy retrieval using Sentence Transformers and ChromaDB.
-   Successfully generated and validated 15 retention briefs.

------------------------------------------------------------------------

## How to Run

### 1. Clone or open the project

Open the project folder in a terminal or VS Code.

### 2. Create and activate a virtual environment

Windows PowerShell:

``` powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

``` powershell
pip install -r requirements.txt
```

### 4. Generate the project data

``` powershell
python generate_data.py
```

### 5. Run the pipeline

Run the scripts in the order required by their dependencies:

``` powershell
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
```

Run the support components and retention workflow:

``` powershell
python src/test_llm_client.py
python -m src.copilot
```

> Run scripts from the repository root. If a script combines multiple
> stages or produces an artifact used by a later stage, ensure that
> artifact has been generated before proceeding.

### 6. Verify the final output

``` powershell
Get-Item outputs/retention_briefs.jsonl | Select-Object Name, Length
Get-Content outputs/retention_briefs.jsonl | Measure-Object -Line
```

The completed run should produce 15 JSONL records for the current
priority list.

------------------------------------------------------------------------

## Limitations

1.  **Synthetic dataset:** The project uses generated/synthetic
    subscriber and recharge data. Results may not reflect real Tata Play
    customer behaviour or operational performance.
2.  **Single observation window:** Recharge behaviour and churn labels
    are based on a defined historical window ending on 31 March 2026.
    Performance may change across seasons or future periods.
3.  **Model generalization:** The model has been evaluated on a held-out
    split from the same generated dataset. Independent real-world
    validation is still required.
4.  **Mock LLM:** The successful Copilot run uses a deterministic
    offline mock LLM interface. Its output demonstrates the workflow and
    validation logic, not the full capabilities of a production language
    model.
5.  **Simplified policy eligibility:** The current retention action
    logic focuses on risk band, tenure, and failed recharges. A
    production system should also enforce all eligibility restrictions,
    including previous offer acceptance, active offers, coupon
    conflicts, and retention-desk approval.
6.  **Limited retrieval evaluation:** Policy retrieval is tested on a
    small local policy corpus. Retrieval quality should be evaluated
    against a larger set of manually labelled questions and expected
    policy passages.
7.  **Small priority sample:** The Retention Copilot processes the 15
    subscribers in the generated priority list. Its action distribution
    should not be interpreted as the distribution across the full
    subscriber base.
8.  **Threshold sensitivity:** Churn classifications near the selected
    probability threshold may change if the data, model, or training
    split changes.

------------------------------------------------------------------------

## Future Improvements

-   Validate the churn model on real, time-separated subscriber data.
-   Add time-based cross-validation and model-drift monitoring.
-   Tune thresholds using business costs and retention campaign
    capacity.
-   Add a dashboard for churn probability, segment profiles, and revenue
    at risk.
-   Improve policy retrieval with a labelled evaluation dataset and
    retrieval-quality metrics.
-   Add complete offer-eligibility checks, offer history, and approval
    workflow integration.
-   Replace the mock LLM with a production model behind a secure API or
    approved local inference server.
-   Add logging, audit trails, human review, and monitoring for
    generated recommendations.
-   Evaluate retention campaign outcomes using controlled experiments.

------------------------------------------------------------------------

## Disclaimer

This is an educational analytics and AI workflow prototype. It is not
connected to Tata Play's production systems and does not make real
customer account changes or issue actual retention offers.
