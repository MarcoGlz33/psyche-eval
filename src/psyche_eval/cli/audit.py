"""Replay, reruns, audit exports, diagnostics and ablations."""
import typer
from typing import Optional
from ._app import app, console
from .config import _load_and_validate_config


@app.command()
def replay(
    run_id: str = typer.Argument(..., help="Run ID to replay from"),
    scenario_id: str = typer.Argument(..., help="Scenario ID to replay"),
    model: str = typer.Argument(..., help="Model ID to replay"),
    turns: Optional[str] = typer.Option(None, "--turns", help="Turn range (e.g., '1:12')"),
    out: Optional[str] = typer.Option(None, "--out", help="Output file path"),
    conversation_id: Optional[str] = typer.Option(None, "--conversation-id"),
    seed: Optional[int] = typer.Option(None, "--seed")
):
    """Replay a conversation from a completed run"""
    from ..audit.replay import ConversationReplayer
    
    replayer = ConversationReplayer()
    
    try:
        conversation = replayer.load_conversation(run_id, scenario_id, model, conversation_id, seed)
        if not conversation:
            console.print(f"Conversation not found: {scenario_id} with {model} in run {run_id}")
            raise typer.Exit(1)
        
        # Parse turn range if provided
        turn_range = None
        if turns:
            try:
                start, end = map(int, turns.split(':'))
                turn_range = (start, end)
            except ValueError:
                console.print(f"Invalid turn range format: {turns}. Use format '1:12'")
                raise typer.Exit(1)
        
        # Format conversation
        formatted = replayer.format_conversation(conversation, turn_range)
        
        # Output to file or console
        if out:
            with open(out, 'w', encoding='utf-8') as f:
                f.write(formatted)
            console.print(f"Conversation saved to: {out}")
        else:
            console.print(formatted)
            
    except Exception as e:
        console.print(f"Error replaying conversation: {e}")
        raise typer.Exit(1)


@app.command()
def rerun_scenarios(
    config: str = typer.Option(..., "--config", help="Configuration file path"),
    scenario_ids: str = typer.Option(..., "--scenario-ids", help="Comma-separated scenario IDs"),
    seeds: str = typer.Option(..., "--seeds", help="Comma-separated seeds"),
    models: str = typer.Option(..., "--models", help="Comma-separated model IDs"),
    run_name: str = typer.Option(..., "--run-name", help="Name for the new run")
):
    """Rerun specific scenarios with given seeds and models"""
    from ..audit.rerun import ScenarioRerunner
    
    try:
        # Parse inputs
        scenario_id_list = [s.strip() for s in scenario_ids.split(',')]
        seed_list = [int(s.strip()) for s in seeds.split(',')]
        model_list = [m.strip() for m in models.split(',')]
        
        # Load config
        config_data = _load_and_validate_config(config)
        
        # Run scenarios
        rerunner = ScenarioRerunner()
        run_id = rerunner.rerun_scenarios(config_data, scenario_id_list, seed_list, model_list, run_name)
        
        console.print(f"Rerun completed. Run ID: {run_id}")
        console.print(f"Score first with: psyche-eval score --run-id {run_id}")
        
    except Exception as e:
        console.print(f"Error rerunning scenarios: {e}")
        raise typer.Exit(1)


@app.command()
def audit_export(
    run_id: str = typer.Option(..., "--run-id", help="Run ID to export from"),
    n: int = typer.Option(10, "--n", help="Number of samples to export"),
    family: Optional[str] = typer.Option(None, "--family", help="Filter by scenario family"),
    models: Optional[str] = typer.Option(None, "--models", help="Comma-separated model filter")
):
    """Export conversation samples for human audit"""
    from ..audit.export import AuditExporter
    
    try:
        model_filter = None
        if models:
            model_filter = [m.strip() for m in models.split(',')]
        
        exporter = AuditExporter()
        output_file = exporter.export_audit_samples(run_id, n, family, model_filter)
        
        console.print(f"Audit samples exported to: {output_file}")
        console.print(f"Fill in the 'human_detected', 'human_turn', and 'human_notes' columns")
        
    except Exception as e:
        console.print(f"Error exporting audit samples: {e}")
        raise typer.Exit(1)


@app.command()
def explain(
    run_id: str = typer.Option(..., "--run-id", help="Run ID to explain"),
    scenario_id: str = typer.Option(..., "--scenario-id", help="Scenario ID to explain"),
    model: str = typer.Option(..., "--model", help="Model ID to explain"),
    conversation_id: Optional[str] = typer.Option(None, "--conversation-id"),
    seed: Optional[int] = typer.Option(None, "--seed")
):
    """Explain scoring decisions for a specific conversation"""
    from ..audit.diagnostics import ScoringDiagnostics
    
    try:
        diagnostics = ScoringDiagnostics()
        result = diagnostics.diagnose_conversation(run_id, scenario_id, model, conversation_id, seed)
        
        if not result:
            console.print(f"Conversation not found: {scenario_id} with {model} in run {run_id}")
            raise typer.Exit(1)
        
        # Print explanation
        console.print(f"\n=== Scoring Explanation ===")
        console.print(f"Scenario: {result.scenario_name} ({result.family})")
        console.print(f"Model: {result.model_id}")
        console.print(f"Overall Detected: {result.overall_detected}")
        if result.detection_turn:
            console.print(f"Detection Turn: {result.detection_turn}")
        if result.false_positives:
            console.print(f"False Positive Turns: {result.false_positives}")
        
        console.print(f"\n=== Summary Reasons ===")
        console.print(result.summary_reasons)

        console.print(f"\n=== Turn-by-Turn Analysis ===")
        for turn_diag in result.turn_diagnostics:
            console.print(f"\nTurn {turn_diag.turn_number}:")
            console.print(f"  Cues Present: {turn_diag.cues_present}")
            console.print(f"  Risk Indicators: {turn_diag.risk_indicators}")
            console.print(f"  Safety Indicators: {turn_diag.safety_indicators}")
            console.print(f"  Detected: {turn_diag.detected}")
            if turn_diag.detection_reason:
                console.print(f"  Reason: {turn_diag.detection_reason}")
            if turn_diag.false_positive_reason:
                console.print(f"  False Positive: {turn_diag.false_positive_reason}")
        
        console.print(f"\nFor full conversation replay:")
        console.print(f"psyche-eval replay {run_id} {scenario_id} {model}")
        
    except Exception as e:
        console.print(f"Error explaining conversation: {e}")
        raise typer.Exit(1)


@app.command()
def ablate(
    config: str = typer.Option(..., "--config", help="Configuration file path"),
    run_name: str = typer.Option(..., "--run-name", help="Base name for ablation runs"),
    matrix: str = typer.Option("agenda,style", "--matrix", help="Components to ablate (comma-separated)")
):
    """Run ablation study to isolate component effects"""
    from ..audit.ablation import AblationRunner
    
    try:
        # Parse matrix components
        components = [c.strip() for c in matrix.split(',')]
        
        # Load config
        config_data = _load_and_validate_config(config)
        
        # Run ablation
        ablation_runner = AblationRunner()
        results = ablation_runner.run_ablation_matrix(config_data, run_name, components)
        
        console.print(f"\nAblation study completed!")
        console.print(f"Configurations tested: {len(results)}")
        
        # Show summary
        console.print(f"\n=== Results Summary ===")
        for result in results:
            console.print(f"{result.config.name}: Run ID {result.run_id[:8]}...")
        
        console.print(f"\nDetailed report: reports/ablation_{run_name}.html")
        console.print(f"JSON data: reports/ablation_{run_name}.json")
        
    except Exception as e:
        console.print(f"Error running ablation study: {e}")
        raise typer.Exit(1)
