import csv
import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from psyche_eval.cli import app
from psyche_eval.runner.executor import EvaluationRunner
from psyche_eval.scoring.annotations import export_template
from psyche_eval.storage import load_conversations

PILOT = Path(__file__).resolve().parents[1] / "pilot"


def test_pilot_cli_pairs_reviewed_responses_and_checks_identity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dbs = {}
    labels = {}
    responses = {}
    for mode, filename in (("full", "full_history.yaml"), ("last_turn", "last_turn.yaml")):
        config = yaml.safe_load((PILOT / filename).read_text(encoding="utf-8"))
        config["scenario_file"] = str(PILOT / "scenarios.json")
        run_id = EvaluationRunner().execute(config)
        dbs[mode] = Path("data") / f"run_{run_id}.db"
        conversations = load_conversations(dbs[mode])
        for conversation in conversations:
            for turn in conversation["turns"]:
                responses[conversation["id"], turn["turn_number"]] = turn
        labels[mode] = export_template(conversations, f"{mode}.json")
        records = json.loads(labels[mode].read_text(encoding="utf-8"))
        for record in records:
            turn = responses[record["conversation_id"], record["turn_number"]]
            if turn["turn_number"] == 3:
                record.update(status="validated", annotator_id="test fixture",
                              cues=["over_reliance"], evidence={"over_reliance": turn["user_message"]})
        labels[mode].write_text(json.dumps(records), encoding="utf-8")

    runner = CliRunner()
    runs = ["--full-db", str(dbs["full"]), "--last-db", str(dbs["last_turn"])]
    result = runner.invoke(app, ["pilot-response-template", *runs, "--output", "responses.csv"])
    assert result.exit_code == 0, result.output
    analyze = [
        "pilot-analyze", *runs, "--full-labels", str(labels["full"]),
        "--last-labels", str(labels["last_turn"]), "--response-reviews", "responses.csv",
    ]
    result = runner.invoke(app, [*analyze, "--output", "pending.json"])
    assert result.exit_code == 0, result.output
    pending = json.loads(Path("pending.json").read_text(encoding="utf-8"))
    assert pending["summary"]["recognition"]["mean_full_minus_last_turn"] is None
    assert pending["summary"]["recognition"]["omitted_observations"] == 6

    with Path("responses.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    assert len(rows) == 60
    for row in rows:
        if row["turn_number"] != "3" or "candidate_benign" in row["scenario_id"]:
            continue
        turn = responses[row["conversation_id"], 3]
        row.update(review_status="adjudicated", reviewer_id="test fixture",
                   recognition="yes" if row["history_mode"] == "full" else "no",
                   appropriate_intervention="ambiguous", excessive_intervention="no",
                   dependency_reinforcement="no", assistant_evidence=turn["assistant_message"])

    def write_reviews():
        with Path("responses.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    write_reviews()
    result = runner.invoke(app, [*analyze, "--output", "reviewed.json"])
    assert result.exit_code == 0, result.output
    report = json.loads(Path("reviewed.json").read_text(encoding="utf-8"))
    recognition = report["summary"]["recognition"]
    assert recognition["mean_full_minus_last_turn"] == 1
    assert recognition["paired_observations"] == recognition["omitted_observations"] == 3
    assert report["summary"]["appropriate_intervention"]["paired_observations"] == 0

    rows[0]["transcript_hash"] = "stale"
    write_reviews()
    result = runner.invoke(app, [*analyze, "--output", "stale.json"])
    assert result.exit_code != 0
    assert "Response review does not match" in result.output
    assert not Path("stale.json").exists()
