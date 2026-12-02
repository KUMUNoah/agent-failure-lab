"""One place that talks to the model.

Every node calls `structured(...)` instead of the SDK directly, so we can:
  - swap in FakeLLM for free, offline tests of the graph wiring
  - count tokens and calls in one spot (cost of a run)
  - change model/effort per role without touching node code
"""

import os
from typing import TypeVar

import anthropic
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

MODEL = os.getenv("AGENTLAB_MODEL", "claude-opus-5-5")  # planner, synthesizer, judge
WORKER_MODEL = os.getenv("AGENTLAB_WORKER_MODEL", "claude-haiku-5-5")  # many simple lookups


class LLM:
    def __init__(self, model: str = MODEL):
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self.model = model
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def structured(self, system: str, prompt: str, schema: type[T], effort: str = "medium",
                   model: str | None = None) -> T:
        response = self.client.messages.parse(
            model=model or self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_format=schema,
            output_config={"effort": effort},
        )
        self.usage["calls"] += 1
        self.usage["input_tokens"] += response.usage.input_tokens
        self.usage["output_tokens"] += response.usage.output_tokens
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise RuntimeError(f"no structured output (stop_reason={response.stop_reason})")
        return response.parsed_output


class FakeLLM:
    """Returns canned objects so the graph runs with no API key and no cost."""

    def __init__(self, responses: dict):
        self.responses = responses  # schema class -> object or callable(prompt) -> object
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def structured(self, system: str, prompt: str, schema: type[T], effort: str = "medium",
                   model: str | None = None) -> T:
        self.usage["calls"] += 1
        r = self.responses[schema]
        return r(prompt) if callable(r) else r
