
"""Ticket classification for the Tata Play Retention Copilot."""

from src.llm_client import LLMClient, LLMClientError


class TicketClassifier:
    """Classify customer support tickets into predefined categories."""

    VALID_CATEGORIES = {
        "billing",
        "signal",
        "plan_change",
        "cancellation"
    }

    def __init__(self, llm_client=None):
        self.client = llm_client or LLMClient()

    def classify(self, ticket_text):
        """Return the category assigned to a customer ticket."""

        if not isinstance(ticket_text, str) or not ticket_text.strip():
            raise ValueError("Ticket text cannot be empty.")

        system_prompt = """
TICKET CLASSIFIER

You are a customer support ticket classification assistant
for Tata Play.

Classify each ticket into exactly one of these categories:

- billing
- signal
- plan_change
- cancellation

Examples:

Ticket: I was charged twice for my monthly recharge.
Category: billing

Ticket: My television is showing no signal.
Category: signal

Ticket: I want to upgrade my current subscription plan.
Category: plan_change

Ticket: Please cancel my Tata Play subscription.
Category: cancellation

Return only the label.
Do not provide explanations or additional text.
"""

        result = self.client.chat(
            system_prompt=system_prompt,
            user_prompt=ticket_text,
            max_tokens=50
        )

        category = result["content"].strip().lower()

        # Validate the returned category.
        if category not in self.VALID_CATEGORIES:
            raise ValueError(
                f"Invalid category returned by LLM: {category}"
            )

        return category
