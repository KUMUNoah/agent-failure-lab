"""Controlled failure injection for workers.

The experiment needs failures we can dial up and reproduce, not ones that happen by luck.
A seeded RNG decides, per (run, subtask), whether a worker fails and how.

Failure modes, from loudest to quietest:
  - crash:        the worker raises an exception
  - timeout:      the worker takes too long
  - empty:        the worker "succeeds" but returns nothing useful
  - hallucinate:  the worker returns a confident answer with no sources (the dangerous one)
"""

import random
from dataclasses import dataclass, field

FAULT_TYPES = ["crash", "timeout", "empty", "hallucinate"]


class InjectedCrash(Exception):
    pass


class InjectedTimeout(Exception):
    pass


@dataclass
class FaultConfig:
    rate: float = 0.0  # probability that a given worker call is faulted
    types: list[str] = field(default_factory=lambda: list(FAULT_TYPES))
    seed: int = 0

    def pick(self, run_id: int, subtask_id: int, attempt: int) -> str | None:
        """Deterministic: the same run/subtask/attempt always gets the same fault."""
        rng = random.Random(f"{self.seed}-{run_id}-{subtask_id}-{attempt}")
        if rng.random() >= self.rate:
            return None
        return rng.choice(self.types)
