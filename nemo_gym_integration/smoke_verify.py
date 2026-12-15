"""Offline smoke test of the NeMo Gym verification endpoint."""

from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from nemo_gym.server_utils import ServerClient

from nemo_gym_integration.resources_servers.equal_compute.app import (
    EqualComputeResourcesServer,
    EqualComputeResourcesServerConfig,
)


def make_payload(task, gold, text):

    output = []

    if text is not None:
        output.append({
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": [],
            }],
        })

    return {
        "task": task,
        "gold": gold,
        "responses_create_params": {
            "input": [{
                "role": "user",
                "content": "Offline verification test",
            }],
        },
        "response": {
            "id": "resp_test",
            "object": "response",
            "created_at": 0.0,
            "model": "offline-test",
            "output": output,
            "status": "completed",
            "tool_choice": "auto",
            "tools": [],
            "parallel_tool_calls": False,
        },
    }


def main():

    config = EqualComputeResourcesServerConfig(
        host="127.0.0.1",
        port=8080,
        entrypoint="",
        name="equal_compute",
    )

    server = EqualComputeResourcesServer(
        config=config,
        server_client=MagicMock(spec=ServerClient),
    )

    app = server.setup_webserver()

    cases = [
        ("math", "42", "Answer: 42", 1.0),
        ("math", "42", "Answer: 41", 0.0),
        ("math", "42", None, 0.0),
        ("hotpotqa", "Paris", "Answer: Paris", 1.0),
        ("hotpotqa", "Paris", "Answer: London", 0.0),
        ("hotpotqa", "Paris", None, 0.0),
    ]

    with TestClient(app) as client:

        for task, gold, text, expected in cases:

            response = client.post(
                "/verify",
                json=make_payload(task, gold, text),
            )

            assert response.status_code == 200, (
                response.text
            )

            result = response.json()

            assert result["reward"] == expected, result

            assert result["correct"] == bool(expected)

            print(
                task,
                "| answer:", text,
                "| HTTP:", response.status_code,
                "| reward:", result["reward"],
                "| PASS",
            )

        invalid = make_payload(
            "unsupported_task", "42", "Answer: 42"
        )

        response = client.post("/verify", json=invalid)

        assert response.status_code == 422

        print("Invalid task | HTTP 422 | PASS")

    print("\nAll 7 NeMo Gym endpoint tests passed.")


if __name__ == "__main__":
    main()
