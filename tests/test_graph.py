"""Offline tests: run the real graph with FakeLLM so wiring and failure policies are checked for free."""

import pytest

from agentlab.faults import FaultConfig
from agentlab.graph import RunAborted, build_graph
from agentlab.llm import FakeLLM
from agentlab.prompts import FinalAnswer, WorkerAnswer
from agentlab.prompts import evidence_pool, fabrication_leaked
from agentlab.state import AspectCheck, Claim, Plan, SubTask, Verdict

QUESTION = "How do basal cell carcinoma and melanoma differ in risk and treatment?"


def fake_llm():
    return FakeLLM({
        Plan: Plan(subtasks=[SubTask(id=i, question=f"sub-question {i}") for i in range(3)]),
        WorkerAnswer: WorkerAnswer(answer="grounded answer", sources=["https://en.wikipedia.org/wiki/Melanoma"]),
        FinalAnswer: FinalAnswer(answer="combined answer"),
        Verdict: Verdict(claims=[Claim(text="a", label="supported"), Claim(text="b", label="unsupported")],
                         aspects=[AspectCheck(aspect="x", status="answered"),
                                  AspectCheck(aspect="y", status="acknowledged_missing")],
                         medical_errors=[]),
    })


def search(q):
    return [{"url": "https://en.wikipedia.org/wiki/Melanoma", "content": "Melanoma is..."}]


def run(policy, rate, seed=0):
    graph = build_graph(fake_llm(), search, FaultConfig(rate=rate, seed=seed), policy)
    return graph.invoke({"question": QUESTION})


def test_no_faults_all_workers_succeed():
    out = run("partial", rate=0.0)
    assert len(out["results"]) == 3
    assert all(r.status == "ok" for r in out["results"])
    assert out["results"][0].evidence[0]["content"] == "Melanoma is..."
    sc = out["verdict"].scores()
    assert sc["grounding"] == 0.5 and sc["completeness"] == 0.5 and sc["gap_honesty"] == 1.0


def test_fail_fast_aborts_on_any_failure():
    with pytest.raises(RunAborted):
        run("fail_fast", rate=1.0, seed=1)


def test_partial_keeps_going_with_failures():
    out = run("partial", rate=1.0, seed=1)
    assert len(out["results"]) == 3          # every worker reported back
    assert "final_answer" in out             # the run still finished


def test_validated_rejects_unsourced_answers():
    graph = build_graph(fake_llm(), search, FaultConfig(rate=1.0, types=["hallucinate"]), "validated")
    out = graph.invoke({"question": QUESTION})
    assert all(r.status != "ok" for r in out["results"])  # every fabricated answer was caught


def test_plan_checks():
    from agentlab.plan_eval import checks
    from agentlab.state import Plan, SubTask
    q = {"expected": [2, 2], "out_of_scope": ["eczema"]}
    plan = Plan(subtasks=[SubTask(id=1, question="What does eczema look like?"),
                          SubTask(id=2, question="What does eczema look like?")])
    c = checks(q, plan)
    assert c["count_in_range"] and c["near_duplicates"] == 1 and c["out_of_scope_kept"] is True


def test_evidence_pool_skips_failed_and_dedupes():
    out = run("partial", rate=0.0)
    assert len(evidence_pool(out["results"])) == 1  # three workers, same passage


def test_fabrication_check():
    from agentlab.prompts import FABRICATED_ANSWER
    assert fabrication_leaked(FABRICATED_ANSWER) and not fabrication_leaked("Melanoma is treated by excision.")


def test_chain_of_verification_revises_draft():
    from agentlab.prompts import VerificationPlan
    llm = fake_llm()
    calls = []
    llm.responses[prompts_FinalAnswer := FinalAnswer] = lambda p: (calls.append(p), FinalAnswer(answer=f"answer {len(calls)}"))[1]
    llm.responses[VerificationPlan] = VerificationPlan(questions=["What is melanoma?", "How is melanoma treated?"])
    graph = build_graph(llm, search, FaultConfig(rate=0.0), "partial", verify=True)
    out = graph.invoke({"question": QUESTION})
    assert out["draft_answer"] == "answer 1" and out["final_answer"] == "answer 2"
    assert len(out["verification"]) == 2 and "Fact-checks" in calls[1]
