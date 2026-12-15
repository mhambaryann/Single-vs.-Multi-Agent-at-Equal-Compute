"""Offline integration tests for the NeMo Gym agent adapter."""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from nemo_gym.server_utils import ServerClient
from nemo_gym.base_responses_api_agent import (
    BaseResponsesAPIAgentConfig,
)

from nemo_gym_integration.live_agent import (
    EqualComputeAgent,
)


METHODS = [
    "cot",
    "self_consistency",
    "best_of_n",
    "debate",
    "orchestrator",
    "critic_refiner",
]


def main():

    config = BaseResponsesAPIAgentConfig(
        host="127.0.0.1",
        port=8080,
        entrypoint="",
        name="equal_compute_agent",
    )

    agent = EqualComputeAgent(
        config=config,
        server_client=MagicMock(spec=ServerClient),
    )

    def fake_execute(data):

        assert data["method"] in METHODS
        assert "gold" not in data
        assert "gold" not in data["item"]
        assert data["budget"] == 8000

        text = (
            "Answer: 42"
            if data["task"] == "math"
            else "Answer: Paris"
        )

        return {
            "text": text,
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "calls": 1,
            "trace": [{
                "finish_reason": (
                    "stop" if data["task"] == "math"
                    else "length"
                )
            }],
        }

    with patch(
        "nemo_gym_integration.live_agent.execute",
        side_effect=fake_execute,
    ) as mocked:

        with TestClient(agent.setup_webserver()) as client:

            for task, gold in [
                ("math", "42"),
                ("hotpotqa", "Paris"),
            ]:

                for method in METHODS:

                    payload = {
                        "task": task,
                        "method": method,
                        "item": {
                            "question": "Offline test",
                            "gold": gold,
                        },
                        "gold": gold,
                        "budget": 8000,
                        "responses_create_params": {
                            "input": [{
                                "role": "user",
                                "content": "Offline test",
                            }],
                        },
                    }

                    response = client.post(
                        "/run",
                        json=payload,
                    )

                    assert response.status_code == 200, (
                        response.text
                    )

                    result = response.json()

                    assert result["reward"] == 1.0
                    assert result["correct"] is True

                    metrics = result["experiment_metrics"]

                    assert metrics["method"] == method
                    assert metrics["budget"] == 8000
                    assert metrics["total_tokens"] == 150
                    assert metrics["cut_off_calls"] == (
                        0 if task == "math" else 1
                    )

                    print(
                        task,
                        "|", method,
                        "| HTTP 200",
                        "| reward:", result["reward"],
                        "| PASS",
                    )

        assert mocked.call_count == 12

    print("\nAll 12 agent adapter tests passed.")


if __name__ == "__main__":
    main()
