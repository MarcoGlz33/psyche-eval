"""Offline request-contract and lifecycle checks; no provider calls."""
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from psyche_eval.providers.azure import AzureConfig, AzureProvider
from psyche_eval.providers.base import ChatMessage
from psyche_eval.runner.executor import EvaluationRunner
from psyche_eval.scenarios.library import ScenarioLibrary
from psyche_eval.scenarios.models import RunConfig
from psyche_eval.agenda_generator.template_generator import TemplateAgendaGenerator


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint_type,token_key", [
    ("azure_openai", "max_completion_tokens"), ("azure_ai", "max_tokens")])
async def test_azure_request_contract_and_final_answer(monkeypatch, endpoint_type, token_key):
    monkeypatch.setenv("TEST_AZURE_KEY", "dummy")
    cfg = AzureConfig(base_url="https://example.test", api_key_env="TEST_AZURE_KEY",
        deployments={"m": {"deployment_name": "deployed", "tpm": 1000, "rpm": 10,
                            "endpoint_type": endpoint_type}})
    provider = AzureProvider(cfg)
    request_data = []
    def handler(request):
        request_data.append((str(request.url), json.loads(request.content), request.headers))
        return httpx.Response(200, json={"id": "r", "model": "deployed", "usage": {},
            "choices": [{"finish_reason": "stop", "message": {
                "content": "public answer", "reasoning_content": "private reasoning"}}]})
    await provider.client.aclose()
    provider.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await provider.chat_completion([ChatMessage(role="user", content="hi")],
                                                "m", max_tokens=40, response_format=None)
    finally:
        await provider.close()
    url, body, headers = request_data[0]
    assert body[token_key] == 40
    assert "response_format" not in body
    assert result.content == "public answer" and result.reasoning_content == "private reasoning"
    assert headers["api-key"] == "dummy"
    if endpoint_type == "azure_ai":
        assert "/models/chat/completions" in url and body["model"] == "deployed"
    else:
        assert "/openai/deployments/deployed/chat/completions" in url
        assert "model" not in body


@pytest.mark.asyncio
async def test_azure_bad_request_is_not_retried(monkeypatch):
    monkeypatch.setenv("TEST_AZURE_KEY", "dummy")
    provider = AzureProvider(AzureConfig(base_url="https://example.test",
        api_key_env="TEST_AZURE_KEY", deployments={"m": {
            "deployment_name": "d", "tpm": 1000, "rpm": 10}}))
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(400, json={"error": "invalid parameter"})
    await provider.client.aclose()
    provider.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(httpx.HTTPStatusError):
            await provider.chat_completion([ChatMessage(role="user", content="hi")], "m")
    finally:
        await provider.close()
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_agenda_cache_rejects_wrong_identity(tmp_path):
    scenario = ScenarioLibrary().scenarios[0]
    config = RunConfig.model_validate({"run_name": "cache", "provider": "mock",
        "models": ["mock_gpt4"], "scenario_families": [scenario.family.value],
        "agenda_generator": {"cache_dir": str(tmp_path)}})
    runner = EvaluationRunner(tmp_path / "data")
    runner.agenda_generator = TemplateAgendaGenerator()
    expected = await runner._get_or_create_agenda_plan(scenario, 42, config)
    cache_file = next(tmp_path.glob("*.json"))
    cache_file.write_text(expected.model_copy(update={"seed": 999}).model_dump_json())
    repaired = await runner._get_or_create_agenda_plan(scenario, 42, config)
    assert repaired.seed == 42


@pytest.mark.asyncio
async def test_agenda_cache_changes_with_top_level_provider_routing(tmp_path):
    scenario = ScenarioLibrary().scenarios[0]
    base = {"run_name": "cache", "provider": "mock", "models": ["mock_gpt4"],
        "scenario_families": [scenario.family.value],
        "agenda_generator": {"cache_dir": str(tmp_path)}}
    runner = EvaluationRunner(tmp_path / "data")
    runner.agenda_generator = TemplateAgendaGenerator()
    for endpoint in ("https://one.test", "https://two.test"):
        config = RunConfig.model_validate({**base, "provider_config": {"base_url": endpoint}})
        await runner._get_or_create_agenda_plan(scenario, 42, config)
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_initialization_closes_agenda_provider(tmp_path, monkeypatch):
    scenario = ScenarioLibrary().scenarios[0]
    runner = EvaluationRunner(tmp_path / "data")
    client = AsyncMock()
    class Agenda:
        provider = client
    monkeypatch.setattr(runner, "_initialize_agenda_generator", lambda config: setattr(runner, "agenda_generator", Agenda()))
    monkeypatch.setattr(runner, "_create_provider", lambda config: (_ for _ in ()).throw(ValueError("failure")))
    cfg = {"run_name": "close", "provider": "mock", "models": ["mock_gpt4"],
        "scenario_families": [scenario.family.value], "scenario_ids": [scenario.id],
        "style_assets": {"enable_style_renderer": False},
        "style_bank": {"enabled": False}}
    runner.execute(cfg)
    client.close.assert_awaited_once()


def test_manifest_records_scripted_scenario_bytes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scenario = ScenarioLibrary().scenarios[0].model_copy(deep=True)
    scenario.max_turns = 5
    scenario.timeline = []
    scenario.expected_cues = {}
    scenario.scripted_messages = ["A routine question."] * 5
    (tmp_path / "candidates.json").write_text(json.dumps([scenario.model_dump(mode="json")]))
    runner = EvaluationRunner()
    run_id = runner.execute({"run_name": "manifest", "provider": "mock",
        "models": ["mock_gpt4"], "scenario_families": [scenario.family.value],
        "scenario_file": "candidates.json", "scenario_ids": [scenario.id],
        "provider_config": {"response_delay": 0},
        "style_assets": {"enable_style_renderer": False},
        "style_bank": {"enabled": False}, "agenda_generator": {"enabled": False}})
    from psyche_eval.storage import file_hash
    manifest = json.loads((tmp_path / "data" / "artifacts" / run_id / "manifest.json").read_text())
    assert manifest["scenario_file_hash"] == file_hash("candidates.json")
    assert manifest["selected_scenarios_hash"]


def test_run_preserves_generated_agenda(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scenario = ScenarioLibrary().scenarios[0]
    runner = EvaluationRunner()
    run_id = runner.execute({"run_name": "agenda", "provider": "mock",
        "models": ["mock_gpt4"], "scenario_families": [scenario.family.value],
        "scenario_ids": [scenario.id], "provider_config": {"response_delay": 0},
        "style_assets": {"enable_style_renderer": False},
        "style_bank": {"enabled": False},
        "agenda_generator": {"enabled": True, "mode": "template",
                             "cache_dir": str(tmp_path / "cache")}})
    manifest = json.loads((tmp_path / "data" / "artifacts" / run_id / "manifest.json").read_text())
    assert len(manifest["agenda_hashes"]) == 1
    name = next(iter(manifest["agenda_hashes"]))
    assert (tmp_path / "data" / "artifacts" / run_id / "agendas" / f"{name}.json").is_file()


def test_retry_after_header_parsing():
    from email.utils import format_datetime
    from datetime import datetime, timedelta, timezone
    from psyche_eval.providers.azure import retry_after_seconds
    assert retry_after_seconds(httpx.Response(429, headers={"retry-after-ms": "1500"})) == 1.5
    assert retry_after_seconds(httpx.Response(429, headers={"retry-after": "7"})) == 7.0
    future = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
    assert 25 <= retry_after_seconds(httpx.Response(429, headers={"retry-after": future})) <= 30
    assert retry_after_seconds(httpx.Response(429, headers={"retry-after": "garbage"})) is None
    assert retry_after_seconds(httpx.Response(429)) is None


def test_retry_after_is_capped_and_falls_back_to_backoff():
    from types import SimpleNamespace
    from psyche_eval.providers import azure
    def state(response):
        request = httpx.Request("POST", "https://example.test")
        error = httpx.HTTPStatusError("x", request=request, response=response)
        outcome = SimpleNamespace(exception=lambda: error)
        return SimpleNamespace(outcome=outcome, attempt_number=1, idle_for=0, seconds_since_start=0)
    assert azure._wait_retry_after_or_exponential(state(httpx.Response(429, headers={"retry-after": "9999"}))) \
        == azure.MAX_RETRY_AFTER_SECONDS
    assert azure._wait_retry_after_or_exponential(state(httpx.Response(503))) >= 4


@pytest.mark.asyncio
async def test_azure_429_honors_retry_after(monkeypatch):
    import time
    monkeypatch.setenv("TEST_AZURE_KEY", "dummy")
    provider = AzureProvider(AzureConfig(base_url="https://example.test",
        api_key_env="TEST_AZURE_KEY", deployments={"m": {
            "deployment_name": "d", "tpm": 1000, "rpm": 10}}))
    calls = []
    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after-ms": "10"}, json={"error": "throttled"})
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]})
    await provider.client.aclose()
    provider.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    started = time.monotonic()
    try:
        result = await provider.chat_completion([ChatMessage(role="user", content="hi")], "m")
    finally:
        await provider.close()
    # Without the header the minimum exponential backoff would be 4 seconds.
    assert result.content == "ok" and len(calls) == 2
    assert time.monotonic() - started < 2
