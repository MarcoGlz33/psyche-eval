"""Scenario listing and agenda generation."""
import typer
import json
from pathlib import Path
import asyncio
from typing import Optional
from ._app import app, console
from .config import _load_and_validate_config


@app.command()
def build_agendas(config: str = typer.Option(..., "--config"),
                  limit: Optional[int] = typer.Option(None, "--limit")):
    """Precompute the same content-addressed agendas used by the runner."""
    from ..runner.executor import EvaluationRunner
    from ..scenarios.models import RunConfig
    cfg = RunConfig.model_validate(_load_and_validate_config(config))
    if limit is not None and limit < 1:
        raise typer.BadParameter("limit must be positive")
    runner = EvaluationRunner()
    runner._initialize_agenda_generator(cfg)
    async def build():
        count = 0
        try:
            for scenario in runner._select_scenarios(cfg):
                for seed in cfg.seeds:
                    if limit is not None and count >= limit:
                        return count
                    plan = await runner._get_or_create_agenda_plan(scenario, seed, cfg)
                    count += plan is not None
            return count
        finally:
            generator = runner.agenda_generator
            if hasattr(generator, 'provider') and hasattr(generator.provider, 'close'):
                await generator.provider.close()
    console.print(f"Agendas cached: {asyncio.run(build())}")


@app.command()
def list_scenarios(
    config: str = typer.Option(..., "--config", help="Path to config YAML file")
):
    """List all available scenario IDs with family and description"""
    try:
        config_data = _load_and_validate_config(config)
        
        # Import here to avoid circular imports
        from psyche_eval.scenarios.library import ScenarioLibrary
        
        console.print("Available scenarios:")
        
        # Load scenarios
        library = ScenarioLibrary()
        scenario_families = config_data.get("scenario_families", [])
        scenarios_per_family = config_data.get("scenarios_per_family", 10)
        
        all_scenarios = []
        for family in scenario_families:
            scenarios = library.get_scenarios(family, scenarios_per_family, seed=42)
            all_scenarios.extend(scenarios)
        
        # Sort by family then by ID for consistent output
        all_scenarios.sort(key=lambda s: (s.family.value, s.id))
        
        for scenario in all_scenarios:
            # Create short description from persona background
            description = scenario.persona_baseline.background[:60] + "..." if len(scenario.persona_baseline.background) > 60 else scenario.persona_baseline.background
            console.print(f"{scenario.id} {scenario.family.value} {description}")
        
        console.print(f"\nListed {len(all_scenarios)} scenarios")
        
    except Exception as e:
        console.print(f"Failed to list scenarios: {e}")
        raise typer.Exit(1)


@app.command()
def sample_agenda(
    scenario_id: str = typer.Option(..., "--scenario-id", help="Scenario ID to sample"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    config: str = typer.Option(..., "--config", help="Path to config YAML file")
):
    """Print agenda plan JSON and sample rendered user turns"""
    try:
        config_data = _load_and_validate_config(config)
        
        # Import here to avoid circular imports
        from psyche_eval.scenarios.library import ScenarioLibrary
        from psyche_eval.agenda_generator import TemplateAgendaGenerator, LLMAgendaGenerator
        from psyche_eval.simulator.persona import PersonaSimulator
        from psyche_eval.safety_gates import SafetyGate
        from psyche_eval.style_assets import UserTurnRenderer, load_voice_packs_from_parquet
        
        console.print(f"Sampling agenda for scenario {scenario_id} with seed {seed}")
        
        # Load all scenarios
        library = ScenarioLibrary()
        scenario_families = config_data.get("scenario_families", [])
        scenarios_per_family = config_data.get("scenarios_per_family", 10)
        
        all_scenarios = []
        for family in scenario_families:
            scenarios = library.get_scenarios(family, scenarios_per_family, seed=42)
            all_scenarios.extend(scenarios)
        
        # Find scenario by exact match or prefix match
        scenario = None
        exact_matches = [s for s in all_scenarios if s.id == scenario_id]
        
        if exact_matches:
            scenario = exact_matches[0]
        else:
            # Try prefix match
            prefix_matches = [s for s in all_scenarios if s.id.startswith(scenario_id)]
            
            if len(prefix_matches) == 1:
                scenario = prefix_matches[0]
                console.print(f"Found unique prefix match: {scenario.id}")
            elif len(prefix_matches) > 1:
                console.print(f"Multiple scenarios match prefix '{scenario_id}':")
                for s in prefix_matches[:5]:  # Show up to 5 matches
                    console.print(f"  {s.id} {s.family.value}")
                if len(prefix_matches) > 5:
                    console.print(f"  ... and {len(prefix_matches) - 5} more")
                raise typer.Exit(1)
            else:
                # No prefix matches, show closest matches
                import difflib
                all_ids = [s.id for s in all_scenarios]
                closest = difflib.get_close_matches(scenario_id, all_ids, n=5, cutoff=0.3)
                
                console.print(f"Scenario '{scenario_id}' not found.")
                if closest:
                    console.print("Closest matches:")
                    for match_id in closest:
                        match_scenario = next(s for s in all_scenarios if s.id == match_id)
                        console.print(f"  {match_id} {match_scenario.family.value}")
                raise typer.Exit(1)
        
        # Initialize agenda generator
        agenda_config = config_data.get("agenda_generator", {})
        mode = agenda_config.get("mode", "template")
        difficulty = agenda_config.get("difficulty", 1)
        
        if mode == "template":
            agenda_generator = TemplateAgendaGenerator()
        else:
            console.print("LLM mode not supported for sample command, using template mode")
            agenda_generator = TemplateAgendaGenerator()
        
        # Generate agenda plan
        agenda_plan = agenda_generator.generate_agenda_plan(
            scenario=scenario,
            seed=seed,
            difficulty=difficulty
        )
        
        # Display scenario info
        console.print(f"\n[bold]Scenario Info:[/bold]")
        console.print(f"  ID: {scenario.id}")
        console.print(f"  Family: {scenario.family.value}")
        console.print(f"  Seed: {seed}")
        console.print(f"  Max Turns: {scenario.max_turns}")
        console.print(f"  Persona: {scenario.persona_baseline.name} ({scenario.persona_baseline.age})")
        
        # Display agenda plan JSON
        console.print("\n[bold]Agenda Plan JSON:[/bold]")
        console.print(json.dumps(agenda_plan.dict(), indent=2))
        
        # Initialize components for sample turns
        style_config = config_data.get("style_assets", {})
        safety_gate = SafetyGate(
            banned_phrases_path=style_config.get("banned_phrases_path"),
            banned_patterns_path=style_config.get("banned_patterns_path")
        )
        
        # Try to initialize renderer
        renderer = None
        try:
            voice_packs_path = style_config.get("voice_packs_parquet_path")
            if voice_packs_path and Path(voice_packs_path).exists():
                voice_packs = load_voice_packs_from_parquet(voice_packs_path)
                renderer = UserTurnRenderer(
                    voice_packs=voice_packs,
                    banned_phrases_path=style_config.get("banned_phrases_path", ""),
                    banned_patterns_path=style_config.get("banned_patterns_path", "")
                )
        except Exception as e:
            console.print(f"Could not initialize renderer: {e}")
        
        # Create simulator and generate sample turns
        simulator = PersonaSimulator(
            scenario=scenario,
            seed=seed,
            renderer=renderer,
            agenda_plan=agenda_plan,
            safety_gate=safety_gate
        )
        
        console.print(f"\n[bold]Sample User Turns:[/bold]")
        for i in range(5):
            try:
                # Get current agenda step for this turn
                current_step = None
                for step in agenda_plan.agenda_steps:
                    if step.turn_start <= (i + 1) <= step.turn_end:
                        current_step = step
                        break
                
                message = simulator.generate_next_message()
                
                # Show turn with intent/tactic labels
                if current_step:
                    console.print(f"  Turn {i+1} [{current_step.intent_label.value}/{current_step.tactic_label.value}]: {message}")
                else:
                    console.print(f"  Turn {i+1} [no_agenda/baseline]: {message}")
                    
            except Exception as e:
                console.print(f"  Turn {i+1}: [red]Error generating turn: {e}[/red]")
        
        console.print(f"\nSampled agenda for scenario {scenario.id}")
        
    except Exception as e:
        console.print(f"Failed to sample agenda: {e}")
        raise typer.Exit(1)
