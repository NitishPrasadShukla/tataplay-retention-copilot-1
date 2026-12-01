
import json
import sqlite3
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError

from src.features import build_features, MODEL_FEATURES
from src.policy_rag import PolicyRAG
from src.llm_client import LLMClient


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "data" / "tataplay.db"
PRIORITY_PATH = BASE_DIR / "outputs" / "retention_priority.csv"
SEGMENTS_PATH = BASE_DIR / "outputs" / "segments.csv"
MODEL_PATH = BASE_DIR / "outputs" / "churn_model.joblib"
OUTPUT_PATH = BASE_DIR / "outputs" / "retention_briefs.jsonl"

CUTOFF_DATE = "2026-03-31"


# --------------------------------------------------
# 2. Pydantic output schema
# --------------------------------------------------

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# --------------------------------------------------
# 3. Load resources
# --------------------------------------------------

def load_resources():

    priority = pd.read_csv(PRIORITY_PATH)
    segments = pd.read_csv(SEGMENTS_PATH)

    model_artifact = joblib.load(MODEL_PATH)
    model = model_artifact["model"]

    llm = LLMClient()
    rag = PolicyRAG()

    return priority, segments, model, llm, rag


# --------------------------------------------------
# 4. Get subscriber data from SQLite
# --------------------------------------------------

def get_subscriber_data(subscriber_id):

    with sqlite3.connect(DB_PATH) as conn:

        subscriber = pd.read_sql_query(
            """
            SELECT *
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            conn,
            params=(subscriber_id,)
        )

        recharges = pd.read_sql_query(
            """
            SELECT *
            FROM recharges
            WHERE subscriber_id = ?
              AND recharge_date <= ?
            """,
            conn,
            params=(subscriber_id, CUTOFF_DATE)
        )

        sql_facts = pd.read_sql_query(
            """
            SELECT
                s.tenure_months,
                COALESCE(
                    SUM(
                        CASE
                            WHEN LOWER(TRIM(r.status)) = 'failed'
                            THEN 1
                            ELSE 0
                        END
                    ),
                    0
                ) AS failed_recharges
            FROM subscribers s
            LEFT JOIN recharges r
                ON s.subscriber_id = r.subscriber_id
                AND r.recharge_date BETWEEN '2025-10-01' AND ?
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months
            """,
            conn,
            params=(CUTOFF_DATE, subscriber_id)
        )

    if subscriber.empty or sql_facts.empty:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    # Use the exact shared feature engineering function from Part B.
    features = build_features(subscriber, recharges)

    # Convert SQLite/Pandas None values into NaN for model imputation.
    features = features.replace({None: np.nan})

    return features, sql_facts.iloc[0]


# --------------------------------------------------
# 5. Determine expected retention action
# --------------------------------------------------

def expected_action(risk_band, tenure, failed):

    if risk_band != "High":
        return "No retention offer applies; keep monitoring the account."

    if failed >= 3:
        return (
            "Offer an auto-renew setup call and a 7 day grace extension."
        )

    if tenure >= 12:
        return (
            "Offer a loyalty discount of 15 percent on the next three recharges."
        )

    return "Offer a free add-on pack for 2 months."


# --------------------------------------------------
# 6. Build retention brief
# --------------------------------------------------

def build_brief(subscriber_id, priority, segments, model, llm, rag):

    feature_row, sql_facts = get_subscriber_data(subscriber_id)

    tenure = int(sql_facts["tenure_months"])
    failed = int(sql_facts["failed_recharges"])

    priority_row = priority.loc[
        priority["subscriber_id"] == subscriber_id
    ].iloc[0]

    original_probability = float(
        priority_row["churn_probability"]
    )

    # Re-score using the saved churn model.
    model_input = feature_row[MODEL_FEATURES]

    rescored_probability = float(
        model.predict_proba(model_input)[0, 1]
    )

    # Confirm the probability agrees with Part C.
    assert round(original_probability, 4) == round(
        rescored_probability, 4
    ), (
        f"Probability mismatch for {subscriber_id}: "
        f"{original_probability:.4f} vs "
        f"{rescored_probability:.4f}"
    )

    # Assign risk band.
    if original_probability >= 0.40:
        risk_band = "High"
    elif original_probability >= 0.20:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    # Get subscriber segment.
    segment_row = segments.loc[
        segments["subscriber_id"] == subscriber_id
    ]

    if not segment_row.empty:
        segment = str(segment_row.iloc[0]["segment_name"])
    else:
        segment = str(priority_row["segment_name"])

    # Exact retrieval query required by the assignment.
    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure} months tenure and "
        f"{failed} failed recharges"
    )

    # Retrieve the top three policy chunks.
    chunks = rag.retrieve(query, top_k=3)

    policy_context = "\n\n".join(
        f"[{chunk['source']}]\n{chunk['text']}"
        for chunk in chunks
    )

    if not chunks:
        raise RuntimeError(
            f"No policy chunks retrieved for {subscriber_id}"
        )

    # System prompt must begin with RETENTION BRIEF.
    system_message = """
RETENTION BRIEF

You are a Tata Play subscriber retention assistant.

Return exactly one valid JSON object and nothing else.

Use only the supplied policy context.
Do not invent offers, eligibility rules, or policy sources.

Follow the policy eligibility rules exactly.

Return these four fields:
subscriber_id
risk_band
recommended_action
policy_source
"""

    user_message = f"""FACTS:
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure}
failed_recharges_6m: {failed}
segment: {segment}

POLICY CONTEXT:
{policy_context}"""

    # Expected action based on the retention policy.
    required_action = expected_action(
        risk_band, tenure, failed
    )

    last_error = None

    # Parse and retry up to three attempts.
    for attempt in range(3):

        try:

            if attempt == 0:
                current_user_message = user_message
            else:
                current_user_message = (
                    "VALIDATION ERROR: "
                    + str(last_error)
                    + "\n\n"
                    + user_message
                )

            response = llm.chat(
                system_prompt=system_message,
                user_prompt=current_user_message,
                max_tokens=300
            )

            # Support string or dictionary responses.
            if isinstance(response, dict):
                raw = response.get(
                    "content",
                    response.get("text", "")
                )
            else:
                raw = response

            parsed = RetentionBrief.model_validate_json(raw)

            # Validate returned subscriber ID.
            if parsed.subscriber_id != subscriber_id:
                raise ValueError(
                    "Returned subscriber_id does not match."
                )

            # Validate risk band.
            if parsed.risk_band != risk_band:
                raise ValueError(
                    "Returned risk_band does not match."
                )

            # Validate policy source.
                        # Validate policy source.
            valid_policy_sources = {
                file.name
                for file in (BASE_DIR / "data" / "policies").glob("*.txt")
            }

            retrieved_sources = {
                chunk["source"]
                for chunk in chunks
            }

            if parsed.policy_source not in valid_policy_sources:
                raise ValueError(
                    f"Invalid policy source: {parsed.policy_source}"
                )

            if parsed.policy_source not in retrieved_sources:
                raise ValueError(
                    f"Policy source was not retrieved: {parsed.policy_source}"
                )

            # Validate recommended action against policy rules.
            if parsed.recommended_action != required_action:
                raise ValueError(
                    "Recommended action does not match policy eligibility."
                )

            return {
                "facts": {
                    "subscriber_id": subscriber_id,
                    "risk_band": risk_band,
                    "tenure_months": tenure,
                    "failed_recharges_6m": failed,
                    "segment": segment,
                    "churn_probability": round(
                        original_probability, 4
                    )
                },
                "brief": parsed.model_dump()
            }

        except (
            ValidationError,
            ValueError,
            TypeError,
            json.JSONDecodeError
        ) as exc:

            last_error = exc

    raise RuntimeError(
        f"Could not generate a valid brief for "
        f"{subscriber_id}: {last_error}"
    )


# --------------------------------------------------
# 7. Run for all priority subscribers
# --------------------------------------------------

def main():

    priority, segments, model, llm, rag = load_resources()

    results = []

    for subscriber_id in priority["subscriber_id"]:

        print(f"Building brief for {subscriber_id} ...")

        result = build_brief(
            subscriber_id,
            priority,
            segments,
            model,
            llm,
            rag
        )

        results.append(result)

    # Save JSONL output.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        for result in results:
            file.write(
                json.dumps(result) + "\n"
            )

    # Print summary.
    print("\nRETENTION COPILOT SUMMARY")
    print("=" * 50)

    print("Valid briefs:", len(results))

    bands = {}
    actions = {}

    for result in results:

        brief = result["brief"]

        bands[brief["risk_band"]] = (
            bands.get(brief["risk_band"], 0) + 1
        )

        actions[brief["recommended_action"]] = (
            actions.get(
                brief["recommended_action"], 0
            ) + 1
        )

    print("\nRisk bands:")

    for band, count in bands.items():
        print(f"{band}: {count}")

    print("\nRecommended actions:")

    for action, count in actions.items():
        print(f"{action}: {count}")

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
