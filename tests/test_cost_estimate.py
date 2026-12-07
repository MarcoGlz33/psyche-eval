"""Offline checks for the pre-run token/cost ceiling."""
from pathlib import Path

import yaml
from typer.testing import CliRunner

from psyche_eval.cli import app
from psyche_eval.runner.cost import MESSAGE_OVERHEAD, conversation_tokens
from psyche_eval.runner.executor import EvaluationRunner


def test_history_modes_bound_input_growth():
    lengths = [10, 10, 10]
    full = conversation_tokens(lengths, system_tokens=5, max_tokens=100)
    last = conversation_tokens(lengths, system_tokens=5, max_tokens=100, history_mode="last_turn")
    recent = conversation_tokens(lengths, system_tokens=5, max_tokens=100, history_mode="recent", recent_turns=1)
    reply = 100 + MESSAGE_OVERHEAD
    assert last["input_tokens"] == 3 * (5 + 10)
    # Turn k carries all k-1 earlier user messages and full-length replies.
    assert full["input_tokens"] == 3 * 15 + (10 + reply) * (0 + 1 + 2)
    assert recent["input_tokens"] == 3 * 15 + (10 + reply) * (0 + 1 + 1)
    assert full["output_tokens"] == last["output_tokens"] == 300
    assert full["requests"] == 3


def _azure_config(tmp_path, priced=True):
    deployment = {"deployment_name": "d", "rpm": 10, "tpm": 1000}
    if priced:
        deployment.update(input_cost_per_million=2.0, output_cost_per_million=8.0)
    return {"run_name": "t", "provider": "azure", "models": ["m"], "scenario_families": ["negative_patterns"],
            "scenarios_per_family": 1, "seeds": [1, 2], "replicates": 2, "max_tokens": 500,
            "provider_config": {"base_url": "https://example.invalid", "api_key_env": "UNSET_FOR_TEST",
                                "deployments": {"m": deployment}}}


def test_plan_prices_azure_and_scales_by_seeds_and_replicates(tmp_path):
    plan = EvaluationRunner(str(tmp_path)).plan(_azure_config(tmp_path), user_tokens=100)
    row = plan["estimate"]["models"]["m"]
    assert plan["planned_conversations"] == 4
    assert row["requests"] % 4 == 0 and row["requests"] > 0
    expected = round(row["max_input_tokens"] / 1e6 * 2.0 + row["max_output_tokens"] / 1e6 * 8.0, 4)
    assert row["max_cost_usd"] == expected == plan["estimate"]["max_cost_usd"]


def test_unpriced_deployment_is_not_reported_as_free(tmp_path):
    plan = EvaluationRunner(str(tmp_path)).plan(_azure_config(tmp_path, priced=False))
    assert plan["estimate"]["max_cost_usd"] is None
    assert plan["estimate"]["models"]["m"]["max_cost_usd"] is None
    assert any("input_cost_per_million" in n for n in plan["estimate"]["notes"])


def test_plan_cli_prints_ceiling_for_mock(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = Path(__file__).resolve().parents[1] / "configs" / "quick_mock_config.yaml"
    Path("config.yaml").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    result = CliRunner().invoke(app, ["plan", "--config", "config.yaml"])
    assert result.exit_code == 0, result.output
    assert "Upper-bound usage" in result.output and "0.00" in result.output
