
"""Structured ticket extraction using Pydantic and the offline LLM."""

import json
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.llm_client import LLMClient


class TicketDetails(BaseModel):
    """Validated structure for extracted ticket information."""

    model_config = ConfigDict(extra="forbid")

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


class TicketExtractor:
    """Extract and validate structured fields from support tickets."""

    def __init__(self, llm_client=None, max_attempts=3):
        self.client = llm_client or LLMClient()
        self.max_attempts = max_attempts

    def extract(self, ticket_text):
        """Extract ticket fields and retry when validation fails."""

        if not isinstance(ticket_text, str) or not ticket_text.strip():
            raise ValueError("Ticket text cannot be empty.")

        system_prompt = """
TICKET EXTRACTOR

Extract structured information from the customer support ticket.

Return ONLY a valid JSON object with these exact fields:

{
    "subscriber_id": "TP00125 or null",
    "category": "billing, signal, plan_change, or cancellation",
    "urgency": 1,
    "wants_refund": false
}

Rules:
- subscriber_id must be the subscriber ID if mentioned, otherwise null.
- category must be one of the four permitted categories.
- urgency must be an integer from 1 to 5.
- wants_refund must be true or false.
- Do not include Markdown or explanations.
"""

        user_prompt = ticket_text
        last_error = None

        for attempt in range(self.max_attempts):

            result = self.client.chat(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=200
            )

            try:
                extracted_json = json.loads(result["content"])

                details = TicketDetails.model_validate(extracted_json)

                return details

            except (json.JSONDecodeError, ValidationError, TypeError) as exc:

                last_error = str(exc)

                # Tell the LLM what failed so it can correct its response.
                user_prompt = (
                    f"VALIDATION ERROR: {last_error}\n"
                    f"Please correct the JSON for this original ticket:\n"
                    f"{ticket_text}"
                )

        raise ValueError(
            f"Could not extract valid ticket details after "
            f"{self.max_attempts} attempts. Last error: {last_error}"
        )
