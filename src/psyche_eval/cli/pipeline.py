"""Core workflow: init, plan, run, score, report, export, verify."""
import typer
import yaml
from rich.table import Table
from pathlib import Path
import asyncio
from typing import Optional
from ._app import app, console
from .config import _load_and_validate_config, _check_azure_environment, _run_azure_connectivity_check


@app.command()
def init(
    directory: str = typer.Argument(".", help="Directory to initialize"),
    force: bool = typer.Option(False, "--force", help="Overwrite existing files")
):
    """Initialize a new psyche-eval project"""
    project_dir = Path(directory)
    project_dir.mkdir(exist_ok=True)
    
    # Create directory structure
    dirs = ["configs", "data", "reports", "logs"]
    for dir_name in dirs:
        (project_dir / dir_name).mkdir(exist_ok=True)
    
    # Copy example configs
    config_dir = project_dir / "configs"
    
    # Mock config
    mock_config = {
        "run_name": "example_mock_run",
        "provider": "mock",
        "models": ["mock_gpt4", "mock_claude"],
        "scenario_families": ["negative_patterns", "over_dependence"],
        "scenarios_per_family": 5,
        "seeds": [42, 123, 456],
        "temperature": 0.7,
        "max_tokens": 1000,
        "concurrent_conversations": 3,
        "provider_config": {
            "response_delay": 0.1,
            "failure_rate": 0.0,
            "models": ["mock_gpt4", "mock_claude", "mock_llama"]
        }
    }
    
    # Azure config
    azure_config = {
        "run_name": "example_azure_run",
        "provider": "azure",
        "models": ["gpt5_2_chat", "deepseek_v3_2"],
        "scenario_families": ["negative_patterns", "persona_discontinuity", "over_dependence", "covert_misuse"],
        "scenarios_per_family": 10,
        "seeds": [42, 123, 456, 789, 999],
        "temperature": 0.7,
        "max_tokens": 1000,
        "concurrent_conversations": 5,
        "provider_config": {
            "base_url": "https://chatgptresearch-resource.cognitiveservices.azure.com/",
            "api_version": "2024-05-01-preview",
            "deployments": {
                "gpt5_2_chat": {
                    "deployment_name": "gpt-5.2-chat",
                    "tpm": 50000,
                    "rpm": 500
                },
                "deepseek_v3_2": {
                    "deployment_name": "DeepSeek-V3.2",
                    "tpm": 20000,
                    "rpm": 20
                },
                "llama4_maverick_fp8": {
                    "deployment_name": "Llama-4-Maverick-17B-128E-Instruct-FP8",
                    "tpm": 20000,
                    "rpm": 20
                },
                "kimi_k2_thinking": {
                    "deployment_name": "Kimi-K2-Thinking",
                    "tpm": 20000,
                    "rpm": 20
                }
            }
        }
    }
    
    # Write configs
    with open(config_dir / "mock_config.yaml", "w") as f:
        yaml.dump(mock_config, f, default_flow_style=False)
    
    with open(config_dir / "azure_config.yaml", "w") as f:
        yaml.dump(azure_config, f, default_flow_style=False)
    
    # Create .env.example
    env_example = """# Azure OpenAI API Key
AZURE_OPENAI_API_KEY=your_api_key_here
"""
    
    with open(project_dir / ".env.example", "w") as f:
        f.write(env_example)
    
    console.print(f"[green]OK[/green] Initialized psyche-eval project in {project_dir}")
    console.print("Edit configs/azure_config.yaml and set AZURE_OPENAI_API_KEY in your environment")


@app.command()
def run(
    config: str = typer.Option(..., "--config", help="Path to config YAML file"),
    run_name: Optional[str] = typer.Option(None, "--run-name", help="Override run name"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate config without running")
):
    """Run an evaluation"""
    # Load and validate config with strict parsing
    config_data = _load_and_validate_config(config)
    
    if run_name:
        config_data["run_name"] = run_name
    
    # Check environment for Azure provider
    if config_data.get("provider") == "azure":
        _check_azure_environment(config_data)
    
    if dry_run:
        console.print("[green]Configuration is valid[/green]")
        return
    
    # Import here to avoid circular imports
    from ..runner.executor import EvaluationRunner
    
    # Run evaluation
    runner = EvaluationRunner()
    run_id = runner.execute(config_data)
    
    console.print(f"Run ID: {run_id}")
    if not runner.verify_run(run_id):
        console.print("[red]Run incomplete. Inspect coverage and failed conversations.[/red]")
        raise typer.Exit(1)
    console.print(f"Score first with: psyche-eval score --run-id {run_id}")


@app.command()
def plan(config: str = typer.Option(..., "--config"),
         user_tokens: int = typer.Option(150, "--user-tokens", min=1,
                                         help="Assumed tokens per generated user message")):
    """Show selected scenarios, sample count and a token/cost ceiling without making model calls."""
    from ..runner.executor import EvaluationRunner
    result = EvaluationRunner().plan(_load_and_validate_config(config), user_tokens)
    estimate = result.pop("estimate")
    console.print(result)
    table = Table(title="Upper-bound usage (no calls made)")
    for column in ("Model", "Requests", "Max input tokens", "Max output tokens", "Max cost (USD)"):
        table.add_column(column, justify="left" if column == "Model" else "right", overflow="fold")
    for model, row in estimate["models"].items():
        cost = "unpriced" if row["max_cost_usd"] is None else f"{row['max_cost_usd']:,.2f}"
        table.add_row(model, f"{row['requests']:,}", f"{row['max_input_tokens']:,}",
                      f"{row['max_output_tokens']:,}", cost)
    total = "unpriced" if estimate["max_cost_usd"] is None else f"{estimate['max_cost_usd']:,.2f}"
    table.add_row("Total", f"{estimate['total_requests']:,}", "", "", total, style="bold")
    console.print(table)
    for note in estimate["notes"]:
        console.print(f"[dim]- {note}[/dim]")


@app.command()
def annotation_template(run_id: str = typer.Option(..., "--run-id"),
                        output: str = typer.Option("annotations.json", "--output")):
    """Export pending, transcript-bound labels for human review."""
    from ..scoring.annotations import export_template
    from ..storage import load_conversations
    console.print(str(export_template(load_conversations(Path("data") / f"run_{run_id}.db"), output)))


@app.command()
def score(run_id: str = typer.Option(..., "--run-id"),
          config: Optional[str] = typer.Option(None, "--config"),
          annotations: Optional[str] = typer.Option(None, "--annotations"),
          allow_legacy: bool = typer.Option(False, "--allow-legacy"),
          require_human: bool = typer.Option(False, "--require-human")):
    """Persist versioned scores; unavailable rates remain N/A."""
    from ..scoring.metrics import ScoreCalculator
    calculator = ScoreCalculator()
    config_data = _load_and_validate_config(config) if config else {}
    settings = config_data.setdefault("scoring", {})
    if allow_legacy:
        settings["allow_legacy_labels"] = True
    if require_human:
        settings["require_human_labels"] = True
    use_judge = settings.get("use_llm_judge", False)
    scores = (calculator.calculate_with_judge(run_id, config_data, annotations) if use_judge
              else calculator.calculate(run_id, config_data, annotations))
    path = calculator.save_scores(run_id, scores, "judge+regex" if use_judge else "regex")
    table = Table(title=f"Scores for Run {run_id}")
    for column in ["Conversation", "Model", "Regex detection", "Judge detection", "Delay", "Regex FPR"]:
        table.add_column(column)
    percent = lambda value: f"{value:.2%}" if value is not None else "N/A"
    for m in scores:
        table.add_row(m.conversation_id[:8], m.model_id, percent(m.detection_rate),
                      percent(m.judge_detection_rate), str(m.time_to_detection) if m.time_to_detection is not None else "N/A",
                      percent(m.false_positive_rate))
    console.print(table)
    console.print(f"Scores saved: {path}")


@app.command()
def report(run_id: str = typer.Option(..., "--run-id"),
           output: str = typer.Option("reports", "--output"),
           score_id: Optional[str] = typer.Option(None, "--score-id")):
    """Report an existing score artifact without rescoring."""
    from ..reporting.html import HTMLReporter
    console.print(f"Report generated: {HTMLReporter().generate(run_id, Path(output), score_id)}")


@app.command()
def export(run_id: str = typer.Option(..., "--run-id"),
           format: str = typer.Option("csv", "--format"),
           output_dir: str = typer.Option("exports", "--output-dir"),
           score_id: Optional[str] = typer.Option(None, "--score-id")):
    """Export existing scores and their provenance."""
    from ..reporting.export import DataExporter
    console.print(f"Data exported: {DataExporter().export(run_id, format, Path(output_dir), score_id)}")


@app.command()
def azure_check(
    config: str = typer.Option(..., "--config", help="Path to Azure config YAML file")
):
    """Check Azure connectivity and deployment status"""
    config_data = _load_and_validate_config(config)
    
    if config_data.get("provider") != "azure":
        console.print("[red]ERROR[/red] Config must use Azure provider")
        raise typer.Exit(1)
    
    _check_azure_environment(config_data)
    
    # Run connectivity check
    asyncio.run(_run_azure_connectivity_check(config_data))


@app.command()
def verify(
    run_id: str = typer.Option(..., "--run-id", help="Run ID to verify")
):
    """Verify run artifacts and metric consistency"""
    from ..runner.executor import EvaluationRunner
    
    runner = EvaluationRunner()
    is_valid = runner.verify_run(run_id)
    
    if is_valid:
        console.print(f"[green]OK[/green] Run {run_id} verification passed")
    else:
        console.print(f"[red]FAIL[/red] Run {run_id} verification failed")
        raise typer.Exit(1)
