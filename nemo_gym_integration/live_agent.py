"""NeMo Gym adapter for the existing reasoning methods."""

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import Body, HTTPException

from nemo_gym.base_responses_api_agent import (
    SimpleResponsesAPIAgent,
    BaseResponsesAPIAgentConfig,
)

from nemo_gym.base_resources_server import BaseRunRequest

from nemo_gym.openai_utils import (
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)

from nemo_gym_integration.resources_servers.equal_compute.app import (
    EqualComputeResourcesServer,
    EqualComputeResourcesServerConfig,
    EqualComputeVerifyRequest,
    EqualComputeVerifyResponse,
)

ROOT = Path(__file__).resolve().parents[1]
PROJECT_PYTHON = ROOT / ".venv/bin/python"

Method = Literal[
    "cot",
    "self_consistency",
    "best_of_n",
    "debate",
    "orchestrator",
    "critic_refiner",
]


class EqualComputeRunRequest(BaseRunRequest):
    task: Literal["math", "hotpotqa"]
    method: Method
    item: dict
    gold: str
    budget: int = 8000
    model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    sample_id: int = 0


class EqualComputeAgentResponse(EqualComputeVerifyResponse):
    experiment_metrics: dict


def execute(data):
    """Invoke the original project in its own environment."""

    code = """
import json
import sys
from contextlib import redirect_stdout

from run_experiment import run_method, DEFAULT_OPTIONS
from tasks.registry import get_task

data = json.load(sys.stdin)

options = dict(DEFAULT_OPTIONS)
options.update({
    "k": 3,
    "verifier_share": 0.4,
    "rounds": 1,
    "workers": 2,
    "concurrency": 1,
    "strictness": "standard",
})

temperature = (
    0.7 if data["method"] in
    ("self_consistency", "best_of_n")
    else 0.0
)

with redirect_stdout(sys.stderr):
    task = get_task(data["task"])

    result = run_method(
        data["method"],
        task,
        data["item"],
        budget=data["budget"],
        sample_id=data["sample_id"],
        temperature=temperature,
        model=data["model"],
        options=options,
    )

print(json.dumps(result))
"""

    result = subprocess.run(
        [str(PROJECT_PYTHON), "-c", code],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=1800,
        check=True,
    )

    return json.loads(result.stdout)


class EqualComputeAgent(SimpleResponsesAPIAgent):

    config: BaseResponsesAPIAgentConfig

    async def responses(
        self,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:

        raise HTTPException(
            status_code=501,
            detail="Use /run for the external agent harness.",
        )

    async def run(
        self,
        body: EqualComputeRunRequest = Body(),
    ) -> EqualComputeAgentResponse:

        # Ground truth is reserved for verification.
        item = dict(body.item)
        item.pop("gold", None)

        result = await asyncio.to_thread(
            execute,
            {
                "task": body.task,
                "method": body.method,
                "item": item,
                "budget": body.budget,
                "model": body.model,
                "sample_id": body.sample_id,
            },
        )

        text = result["text"]
        output = []

        if text is not None:
            output.append({
                "id": "msg_" + uuid4().hex,
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                }],
            })

        request = EqualComputeVerifyRequest(
            task=body.task,
            gold=body.gold,
            responses_create_params=body.responses_create_params,
            response={
                "id": "resp_" + uuid4().hex,
                "object": "response",
                "created_at": 0.0,
                "model": body.model,
                "output": output,
                "status": "completed",
                "tool_choice": "auto",
                "tools": [],
                "parallel_tool_calls": False,
            },
        )

        verifier = EqualComputeResourcesServer(
            config=EqualComputeResourcesServerConfig(
                host="127.0.0.1",
                port=8080,
                entrypoint="",
                name="equal_compute",
            ),
            server_client=self.server_client,
        )

        verified = await verifier.verify(request)

        metrics = {
            key: result.get(key)
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "calls",
                "cut_off_calls",
            )
        }

        if metrics["cut_off_calls"] is None:
            trace = result.get("trace") or []

            if trace and all(
                call.get("finish_reason") is not None
                for call in trace
            ):
                metrics["cut_off_calls"] = sum(
                    call["finish_reason"] == "length"
                    for call in trace
                )

        metrics["method"] = body.method
        metrics["budget"] = body.budget

        return EqualComputeAgentResponse(
            **verified.model_dump(),
            experiment_metrics=metrics,
        )


if __name__ == "__main__":
    EqualComputeAgent.run_webserver()
