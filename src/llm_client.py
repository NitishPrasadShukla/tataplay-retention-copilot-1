
"""Reliable offline LLM client for the Tata Play Retention Copilot."""

import mock_llm


class LLMClientError(Exception):
    """Raised when the LLM client cannot complete a request."""


class LLMClient:
    def __init__(
        self,
        api_key="offline-test-key",
        model="mock-model",
        max_retries=3,
        timeout=30
    ):
        if not api_key or not api_key.strip():
            raise ValueError("API key cannot be empty.")

        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self.timeout = timeout
        self.url = mock_llm.URL

    def chat(
        self,
        system_prompt,
        user_prompt,
        max_tokens=300
    ):
        """Send a chat request and return the response details."""

        if not system_prompt or not user_prompt:
            raise ValueError("System and user prompts cannot be empty.")

        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1.")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        current_max_tokens = max_tokens

        # Retry if the response is rate-limited or truncated.
        for completion_attempt in range(3):

            response = None

            # Retry temporary rate-limit errors.
            for attempt in range(self.max_retries):
                try:
                    response = mock_llm.post(
                        self.url,
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json"
                        },
                        json={
                            "model": self.model,
                            "messages": messages,
                            "temperature": 0.0,
                            "max_tokens": current_max_tokens
                        },
                        timeout=self.timeout
                    )

                except Exception as exc:
                    raise LLMClientError(
                        f"Request failed: {exc}"
                    ) from exc

                if response.status_code == 429:
                    if attempt < self.max_retries - 1:
                        continue

                    raise LLMClientError(
                        "Rate limit exceeded after retries."
                    )

                if response.status_code != 200:
                    try:
                        error = response.json().get(
                            "error", {}
                        ).get("message", "Unknown API error")
                    except Exception:
                        error = "Invalid error response"

                    raise LLMClientError(
                        f"API error {response.status_code}: {error}"
                    )

                break

            if response is None:
                raise LLMClientError("No response received.")

            # Validate the response structure.
            try:
                result = response.json()
                choice = result["choices"][0]
                content = choice["message"]["content"]
                finish_reason = choice["finish_reason"]
            except (KeyError, IndexError, TypeError) as exc:
                raise LLMClientError(
                    "Invalid response structure from LLM."
                ) from exc

            # Retry with a larger token limit if truncated.
            if finish_reason == "length":
                current_max_tokens *= 2
                continue

            if finish_reason != "stop":
                raise LLMClientError(
                    f"Unexpected finish reason: {finish_reason}"
                )

            return {
                "content": content,
                "model": result.get("model", self.model),
                "finish_reason": finish_reason,
                "usage": result.get("usage", {})
            }

        raise LLMClientError(
            "Could not obtain a complete response after retries."
        )
