# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import asyncio
import json
import os
import subprocess
from pathlib import Path
from typing import Literal

from nemo_gym.base_resources_server import (
    SimpleResourcesServer,
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
)


ROOT = Path(__file__).resolve().parents[3]
# Primary project interpreter (Python 3.13). Override with EQUAL_COMPUTE_PYTHON
# when the project environment is not at <repo>/.venv.
PROJECT_PYTHON = Path(
    os.environ.get("EQUAL_COMPUTE_PYTHON", ROOT / ".venv/bin/python")
)


class EqualComputeResourcesServerConfig(
    BaseResourcesServerConfig
):
    pass


class EqualComputeVerifyRequest(BaseVerifyRequest):
    task: Literal["math", "hotpotqa"]
    gold: str


class EqualComputeVerifyResponse(BaseVerifyResponse):
    task: str
    gold: str
    predicted: str | None = None
    correct: bool
    f1: float | None = None


def extract_text(response):
    """Extract the final assistant message."""

    for item in reversed(response.output):
        if item.type != "message":
            continue

        if item.role != "assistant":
            continue

        return "\n".join(
            part.text
            for part in item.content
            if part.type == "output_text"
        )

    return None


def score_answer(task, gold, text):
    """Reuse the original project scoring functions."""

    code = """
import json
import sys

from tasks import math_hard, hotpot_task

data = json.load(sys.stdin)

scorers = {
    "math": math_hard.score,
    "hotpotqa": hotpot_task.score,
}

result = scorers[data["task"]](
    {"gold": data["gold"]},
    data["text"],
)

print(json.dumps(result))
"""

    result = subprocess.run(
        [str(PROJECT_PYTHON), "-c", code],
        input=json.dumps({
            "task": task,
            "gold": gold,
            "text": text,
        }),
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=60,
        check=True,
    )

    return json.loads(result.stdout)


class EqualComputeResourcesServer(
    SimpleResourcesServer
):
    config: EqualComputeResourcesServerConfig

    async def verify(
        self,
        body: EqualComputeVerifyRequest,
    ) -> EqualComputeVerifyResponse:

        text = extract_text(body.response)

        score = await asyncio.to_thread(
            score_answer,
            body.task,
            body.gold,
            text,
        )

        return EqualComputeVerifyResponse(
            **body.model_dump(),
            reward=float(score["correct"]),
            predicted=score.get("predicted"),
            correct=bool(score["correct"]),
            f1=score.get("f1"),
        )


if __name__ == "__main__":
    EqualComputeResourcesServer.run_webserver()
