"""Planner prompt variants compared by `python -m agentlab.plan_eval`.

Each variant answers one of the open design questions:
  baseline       - the one-line placeholder: how much do the rules matter at all?
  rules          - the full prompt (cap of 4, independence, self-contained, keep out-of-scope parts)
  rules_example  - rules + one worked example: does showing beat telling?
  by_condition   - one sub-question per condition: fewer workers, but each bundles more
  rules@haiku    - rules on Claude Haiku 5.5: can the cheap model plan as well as Opus?
"""

# The original one-line placeholder, kept as the control
BASELINE = (
    "Split the user's medical question into 2-4 independent sub-questions "
    "that can each be answered alone from a dermatology knowledge base."
)

_INTRO = """You plan research for a team of workers that answer questions about skin lesions.

Each worker gets ONE sub-question and searches a knowledge base covering six conditions:
actinic keratosis, basal cell carcinoma, melanoma, melanocytic nevus (moles),
seborrheic keratosis, and squamous cell carcinoma. Workers cannot see the original
question or each other's work.
"""

_SHARED_RULES = """- Each sub-question must be answerable on its own, without the answer to any other.
- Each sub-question must be self-contained: name the condition(s) explicitly, never "it" or "this".
- Together the sub-questions must cover everything the user asked, with no two asking for the same fact.
- Do not add topics or conditions the user did not ask about.
- If the user asks about a condition that is not one of the six, still give it its own sub-question,
  so the team reports that it isn't covered instead of silently dropping it."""

_OUTRO = "\n\nDo not answer the question. Only plan."

RULES = _INTRO + """
Split the user's question into sub-questions:
- Make one sub-question per distinct thing the question asks. Use 1 if the question is a
  single lookup, and never more than 4.
""" + _SHARED_RULES + _OUTRO

EXAMPLE = """

Example
Question: "What does squamous cell carcinoma look like, and is its outlook worse than seborrheic keratosis?"
Sub-questions:
1. What does squamous cell carcinoma look like?
2. What is the prognosis of squamous cell carcinoma?
3. What is the prognosis of seborrheic keratosis?"""

RULES_EXAMPLE = RULES + EXAMPLE

BY_CONDITION = _INTRO + """
Split the user's question by condition:
- Make one sub-question per condition the user asks about, and put every part of the question
  that concerns that condition into that one sub-question.
- If the question names no condition, make one sub-question per condition it is plausibly about.
- Never more than 4 sub-questions.
""" + _SHARED_RULES + _OUTRO

# name -> (system prompt, model)
VARIANTS = {
    "baseline": (BASELINE, "claude-opus-5-5"),
    "rules": (RULES, "claude-opus-5-5"),
    "rules_example": (RULES_EXAMPLE, "claude-opus-5-5"),
    "by_condition": (BY_CONDITION, "claude-opus-5-5"),
    "rules@haiku": (RULES, "claude-haiku-5-5"),
}
