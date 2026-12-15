"""Real NVIDIA inference through the NeMo Gym agent adapter."""

import json
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from nemo_gym.server_utils import ServerClient
from nemo_gym.base_responses_api_agent import (
    BaseResponsesAPIAgentConfig,
)

from nemo_gym_integration.live_agent import EqualComputeAgent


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

    question = "Calculate 19 multiplied by 23."

    payload = {
        "task": "math",
        "method": "cot",
        "item": {
            "id": "nemo-live-smoke",
            "question": question,
        },
        "gold": "437",
        "budget": 1024,
        "sample_id": 20261216,
        "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "responses_create_params": {
            "input": [{
                "role": "user",
                "content": question,
            }],
        },
    }

    print("Starting real NVIDIA inference...", flush=True)

    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/run", json=payload)

    assert response.status_code == 200, response.text

    result = response.json()

    print("HTTP status:", response.status_code)
    print("Predicted:", result["predicted"])
    print("Correct:", result["correct"])
    print("Reward:", result["reward"])
    print("Metrics:", result["experiment_metrics"])

    out = Path("results/nemo_gym")
    out.mkdir(parents=True, exist_ok=True)

    (out / "live_smoke.json").write_text(
        json.dumps(result, indent=2)
    )

    assert result["correct"] is True, result
    assert result["reward"] == 1.0

    print("\nLive NeMo Gym inference test passed.")


if __name__ == "__main__":
    main()
