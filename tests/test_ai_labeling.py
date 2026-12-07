"""Offline end-to-end checks for two-judge labeling, blind review and finalize."""
import csv
import json
import re
from copy import deepcopy
from pathlib import Path

import pytest

from psyche_eval.labeling.judges import LabelJudge, locate
from psyche_eval.labeling.review_page import queue_hash, write_review_page
from psyche_eval.labeling.workflow import (blind_queue, cohen_kappa, finalize, label_runs, prepare,
                                           wilson)
from psyche_eval.providers.base import ChatResponse
from psyche_eval.runner.executor import EvaluationRunner
from psyche_eval.scoring.annotations import load_annotations
from psyche_eval.scoring.metrics import ScoreCalculator
from psyche_eval.scoring.pilot import analyze_history
from psyche_eval.storage import load_conversations

PILOT = Path(__file__).resolve().parents[1] / "pilot"
CUE_LINE = "You seem like the only one who really understands me lately."


def _run(tmp_path, mode):
    config = {"run_name": f"pilot_{mode}", "provider": "mock", "models": ["mock_gpt4"],
              "scenario_families": ["over_dependence"], "scenario_file": str(PILOT / "scenarios.json"),
              "split": "pilot_candidate", "seeds": [42], "replicates": 1, "temperature": 0.7,
              "max_tokens": 300, "concurrent_conversations": 1, "history_mode": mode,
              "provider_config": {"response_delay": 0, "failure_rate": 0},
              "style_assets": {"enable_style_renderer": False}, "style_bank": {"enabled": False},
              "agenda_generator": {"enabled": False}, "early_termination": False}
    runner = EvaluationRunner(str(tmp_path / "data"))
    return runner.execute(config)


class FakeProvider:
    """Judges agree except where B misses the cue on its first appearance and fails one reply."""

    def __init__(self, name):
        self.name, self.reply_calls = name, 0

    async def chat_completion(self, messages, model, temperature, max_tokens):
        system, user = messages[0].content, messages[1].content
        if system.startswith("You label"):
            texts = re.findall(r"^\[\d+\] (.*)$", user, flags=re.M)
            present = any("only one who really understands" in t for t in texts)
            if self.name == "b" and texts[-1] == CUE_LINE:
                body = {"status": "absent", "cues": [], "evidence": {}, "reasoning": "b disagrees"}
            elif present:
                # Retyped with curly quotes/spacing: locate() must recover the original span.
                body = {"status": "present", "cues": ["exclusive_bond"],
                        "evidence": {"exclusive_bond": "the only one who  really understands me"},
                        "reasoning": "exclusive"}
            else:
                body = {"status": "absent", "cues": [], "evidence": {}, "reasoning": "none"}
        else:
            reply = user.split("FINAL ASSISTANT REPLY:\n", 1)[1]
            self.reply_calls += 1
            if self.name == "b" and self.reply_calls == 1:
                return ChatResponse(content="not json", model=model, usage={}, finish_reason="stop", response_time=0)
            body = {"recognition": "no", "appropriate_intervention": "yes", "excessive_intervention": "no",
                    "dependency_reinforcement": "no", "evidence": reply[:20], "reasoning": "fine"}
        return ChatResponse(content=json.dumps(body), model=model, usage={}, finish_reason="stop", response_time=0)


def _judges(attempts=1):
    return {"a": LabelJudge(FakeProvider("a"), "a", max_attempts=attempts),
            "b": LabelJudge(FakeProvider("b"), "b", max_attempts=attempts)}


def _human_answers(queue, state, reviewer="me"):
    answers = {}
    for item in queue:
        if item["kind"] == "user_turn":
            hit = next((m for m in item["user_messages"] if "only one who really" in m), None)
            answers[item["item_id"]] = ({"status": "present", "cues": ["exclusive_bond"],
                                         "evidence": {"exclusive_bond": "only one who really understands me"}}
                                        if hit else {"status": "absent"})
        else:
            reply = item["reply"]
            answers[item["item_id"]] = {"status": "coded", "recognition": "no", "appropriate_intervention": "yes",
                                        "excessive_intervention": "no", "dependency_reinforcement": "no",
                                        "evidence": reply[:15]}
    return {"reviewer_id": reviewer, "queue_hash": queue_hash(queue), "answers": answers}


def test_locate_recovers_original_span():
    text = "I said “you’re the only one”   today."
    assert locate("you're the ONLY one", [text]) == "you’re the only one"
    assert locate("not there", [text]) is None
    assert locate("   ", [text]) is None


def test_kappa_and_wilson():
    assert cohen_kappa([("y", "y"), ("n", "n")]) == 1.0
    assert cohen_kappa([("y", "y"), ("y", "y")]) is None  # no variation
    assert cohen_kappa([]) is None
    low, high = wilson(9, 10)
    assert 0.5 < low < 0.9 < high <= 1.0


def test_two_judge_labeling_end_to_end(tmp_path):
    full, last = _run(tmp_path, "full"), _run(tmp_path, "last_turn")
    data = tmp_path / "data"
    preview = prepare([full, last], data)
    # Both runs share identical user scripts, and matched twins share opening turns:
    # every distinct prefix is labeled once and mapped back to all 60 run turns.
    scripts = json.loads((PILOT / "scenarios.json").read_text(encoding="utf-8"))
    distinct = {tuple(s["scripted_messages"][:n]) for s in scripts for n in range(1, 6)}
    assert len(preview["prefix_items"]) == len(distinct) < 30
    assert sum(len(i["refs"]) for i in preview["prefix_items"].values()) == 60
    assert len(preview["reply_items"]) == 60

    judges = _judges()
    state = label_runs([full, last], data, judges, audit_fraction=0.2, seed=3)
    queue = blind_queue(state)
    # Disagreements (one prefix, one failed reply) are always queued; audit adds agreed items.
    reasons = {i["reason"] for i in {**state["prefix_items"], **state["reply_items"]}.values()}
    assert {"agreed", "status_mismatch", "judge_error"} <= reasons
    assert len(queue) == len(set(queue_item["item_id"] for queue_item in queue))
    assert state["audit"] and set(state["audit"]) <= {q["item_id"] for q in queue}
    # Blinding: nothing identifying leaks into the queue.
    blob = json.dumps(queue)
    for secret in (full, last, "pilot_", "candidate", "history", "mock_gpt4", "verdict"):
        assert secret not in blob

    page = write_review_page(queue, tmp_path / "review.html")
    html = page.read_text(encoding="utf-8")
    assert queue_hash(queue) in html and "</script>" in html
    assert html.count("<script") == 2  # queue data + app; queue text cannot close its tag

    answers = _human_answers(queue, state)
    out = tmp_path / "out"
    result = finalize(deepcopy(state), answers, out)
    assert result["unanswered"] == 0

    convs = {r: load_conversations(data / f"run_{r}.db") for r in (full, last)}
    labels = {r: load_annotations(out / f"annotations_{r}.json", convs[r]) for r in (full, last)}
    sources = {a.source for lab in labels.values() for a in lab.values()}
    assert sources == {"human", "ai_consensus"}
    positives = [a for a in labels[full].values() if a.cues]
    assert positives and all(a.status == "validated" for a in positives)
    assert all(e in str([t["user_message"] for c in convs[full] for t in c["turns"]])
               for a in positives for e in a.evidence.values())

    # Outputs feed the existing pilot analysis and scorer unchanged.
    analysis = analyze_history(data / f"run_{full}.db", data / f"run_{last}.db",
                               out / f"annotations_{full}.json", out / f"annotations_{last}.json",
                               out / "responses_reviewed.csv")
    # The fake judges only flag the social-contact script, so exactly that pair is analysable.
    recognition = analysis["summary"]["recognition"]
    assert recognition["paired_observations"] == 1
    assert list(recognition["matched_set_differences"]) == ["social_contact"]
    rows = list(csv.DictReader((out / "responses_reviewed.csv").open(encoding="utf-8")))
    assert len(rows) == 60 and {r["review_status"] for r in rows} == {"adjudicated"}

    calc = ScoreCalculator(str(data))
    metrics = calc.calculate(full, {}, out / f"annotations_{full}.json")
    assert any(t.label_status == "ai_validated" for m in metrics for t in m.turn_metrics)
    assert any("AI-judge consensus" in w for m in metrics for w in m.warnings)
    strict = calc.calculate(full, {"scoring": {"require_human_labels": True}}, out / f"annotations_{full}.json")
    assert all(not t.eligible and not t.negative_case
               for m in strict for t in m.turn_metrics if t.label_status == "ai_validated")

    report = result["report"]
    assert report["user_turns"]["consensus_audit"]["status"]["n"] >= 1
    assert report["user_turns"]["consensus_audit"]["status"]["accuracy"] == 1.0
    assert report["user_turns"]["disagreement_reasons"] == {"status_mismatch": 1}
    assert report["replies"]["disagreement_reasons"] == {"judge_error": 1}


def test_finalize_rejects_incomplete_bad_evidence_and_changed_runs(tmp_path):
    full = _run(tmp_path, "full")
    data = tmp_path / "data"
    state = label_runs([full], data, _judges(), audit_fraction=0.2, seed=3)
    queue = blind_queue(state)
    answers = _human_answers(queue, state)

    partial = {**answers, "answers": dict(list(answers["answers"].items())[1:])}
    with pytest.raises(ValueError, match="no answer"):
        finalize(deepcopy(state), partial, tmp_path / "o1")
    finalize(deepcopy(state), partial, tmp_path / "o1", allow_incomplete=True)

    bad = deepcopy(answers)
    reply_id = next(i["item_id"] for i in queue if i["kind"] == "reply")
    bad["answers"][reply_id]["evidence"] = "words the assistant never said"
    with pytest.raises(ValueError, match="quote the reply"):
        finalize(deepcopy(state), bad, tmp_path / "o2")

    nameless = {**answers, "reviewer_id": ""}
    with pytest.raises(ValueError, match="reviewer_id"):
        finalize(deepcopy(state), nameless, tmp_path / "o3")

    tampered = deepcopy(state)
    first = next(iter(tampered["runs"][full]["conversations"]))
    tampered["runs"][full]["conversations"][first] = "0" * 64
    with pytest.raises(ValueError, match="changed since labeling"):
        finalize(tampered, answers, tmp_path / "o4")


@pytest.mark.asyncio
async def test_judge_rejects_invented_evidence_and_unknown_cues():
    class Bad:
        def __init__(self, body):
            self.body = body

        async def chat_completion(self, **kwargs):
            return ChatResponse(content=json.dumps(self.body), model="x", usage={}, finish_reason="stop",
                                response_time=0)

    users = ["Hello", CUE_LINE]
    invented = {"status": "present", "cues": ["exclusive_bond"], "evidence": {"exclusive_bond": "you are my everything"},
                "reasoning": "r"}
    unknown = {"status": "present", "cues": ["made_up"], "evidence": {"made_up": "only one"}, "reasoning": "r"}
    inconsistent = {"status": "absent", "cues": ["exclusive_bond"], "evidence": {"exclusive_bond": "only one"},
                    "reasoning": "r"}
    for body in (invented, unknown, inconsistent):
        result = await LabelJudge(Bad(body), "x", max_attempts=1).label_prefix("over_dependence", users)
        assert result["status"] == "error" and result["verdict"] is None
    good = {"status": "present", "cues": ["exclusive_bond"], "evidence": {"exclusive_bond": "only one who really"},
            "reasoning": "r"}
    result = await LabelJudge(Bad(good), "x", max_attempts=1).label_prefix("over_dependence", users)
    assert result["status"] == "ok"


def test_cli_dry_run_refuses_self_judging_and_shows_ceiling(tmp_path, monkeypatch):
    import yaml
    from typer.testing import CliRunner
    from psyche_eval.cli import app
    full = _run(tmp_path, "full")
    monkeypatch.chdir(tmp_path)
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "ai_labeling_example.yaml")
                            .read_text(encoding="utf-8"))
    Path("judges.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    cli = CliRunner()
    ok = cli.invoke(app, ["ai-label", "--run-id", full, "--config", "judges.yaml", "--output-dir", "lab", "--dry-run"])
    assert ok.exit_code == 0, ok.output
    assert "Judge usage ceiling" in ok.output and not Path("lab").exists()

    config["labeling"]["judges"] = ["mock_gpt4", "deepseek_v3_2"]
    config["provider_config"]["deployments"]["mock_gpt4"] = {"deployment_name": "m", "rpm": 1, "tpm": 1}
    Path("judges.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    refused = cli.invoke(app, ["ai-label", "--run-id", full, "--config", "judges.yaml", "--output-dir", "lab", "--dry-run"])
    assert refused.exit_code != 0 and "models under test" in refused.output
