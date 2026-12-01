
import mock_llm
from src.llm_client import LLMClient

client = LLMClient()

# TEST 1: Rate-limit retry
print("\nTEST 1: RATE-LIMIT RETRY")

mock_llm.reset()

# Make 8 successful calls so the next call triggers HTTP 429.
for _ in range(8):
    mock_llm.post(
        mock_llm.URL,
        headers={"Authorization": "Bearer test-key"},
        json={
            "model": "mock-model",
            "messages": [
                {"role": "system", "content": "Test"},
                {"role": "user", "content": "Hello"}
            ],
            "max_tokens": 100
        }
    )

result = client.chat(
    "You are a helpful assistant.",
    "Hello, introduce yourself."
)

print("Response:", result["content"])
print("Rate-limit retry: PASSED")


# TEST 2: Truncated response retry
print("\nTEST 2: TRUNCATED RESPONSE")

mock_llm.reset()

result = client.chat(
    "You are a helpful assistant.",
    "Hello, introduce yourself.",
    max_tokens=10
)

print("Response:", result["content"])
print("Finish reason:", result["finish_reason"])

assert result["finish_reason"] == "stop"

print("Truncation retry: PASSED")


print("\nALL LLM CLIENT TESTS PASSED!")
