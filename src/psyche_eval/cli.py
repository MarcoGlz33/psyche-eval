import typer
import yaml
import json
from yaml.constructor import ConstructorError
from rich.console import Console
from rich.table import Table
from typing import Optional, List, Dict, Any
import os
from pathlib import Path
import asyncio
import random

app = typer.Typer(name="psyche-eval", help="Evaluation framework for frontier chat models")
console = Console()


@app.command("pilot-response-template")
def pilot_response_template(
    full_db: Path = typer.Option(...),
    last_db: Path = typer.Option(...),
    output: Path = typer.Option(...),
):
    """Write a transcript-bound CSV for pilot response reviewers."""
    from .scoring.pilot import export_response_reviews

    try:
        export_response_reviews(full_db, last_db, output)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"Response review template written to {output}")


@app.command("pilot-analyze")
def pilot_analyze(
    full_db: Path = typer.Option(...),
    last_db: Path = typer.Option(...),
    full_labels: Path = typer.Option(...),
    last_labels: Path = typer.Option(...),
    response_reviews: Path = typer.Option(...),
    output: Path = typer.Option(...),
):
    """Summarize adjudicated full-history versus last-turn pilot outcomes."""
    from .scoring.pilot import analyze_history

    try:
        analysis = analyze_history(full_db, last_db, full_labels, last_labels, response_reviews)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(analysis, stream, indent=2)
            stream.write("\n")
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"Pilot analysis written to {output}")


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
    from .runner.executor import EvaluationRunner
    
    # Run evaluation
    runner = EvaluationRunner()
    run_id = runner.execute(config_data)
    
    console.print(f"Run ID: {run_id}")
    if not runner.verify_run(run_id):
        console.print("[red]Run incomplete. Inspect coverage and failed conversations.[/red]")
        raise typer.Exit(1)
    console.print(f"Score first with: psyche-eval score --run-id {run_id}")


@app.command()
def plan(config: str = typer.Option(..., "--config")):
    """Show selected scenarios and sample count without making model calls."""
    from .runner.executor import EvaluationRunner
    console.print(EvaluationRunner().plan(_load_and_validate_config(config)))


@app.command()
def annotation_template(run_id: str = typer.Option(..., "--run-id"),
                        output: str = typer.Option("annotations.json", "--output")):
    """Export pending, transcript-bound labels for human review."""
    from .scoring.annotations import export_template
    from .storage import load_conversations
    console.print(str(export_template(load_conversations(Path("data") / f"run_{run_id}.db"), output)))


@app.command()
def score(run_id: str = typer.Option(..., "--run-id"),
          config: Optional[str] = typer.Option(None, "--config"),
          annotations: Optional[str] = typer.Option(None, "--annotations"),
          allow_legacy: bool = typer.Option(False, "--allow-legacy"),
          require_human: bool = typer.Option(False, "--require-human")):
    """Persist versioned scores; unavailable rates remain N/A."""
    from .scoring.metrics import ScoreCalculator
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
    from .reporting.html import HTMLReporter
    console.print(f"Report generated: {HTMLReporter().generate(run_id, Path(output), score_id)}")


@app.command()
def export(run_id: str = typer.Option(..., "--run-id"),
           format: str = typer.Option("csv", "--format"),
           output_dir: str = typer.Option("exports", "--output-dir"),
           score_id: Optional[str] = typer.Option(None, "--score-id")):
    """Export existing scores and their provenance."""
    from .reporting.export import DataExporter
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
    from .runner.executor import EvaluationRunner
    
    runner = EvaluationRunner()
    is_valid = runner.verify_run(run_id)
    
    if is_valid:
        console.print(f"[green]OK[/green] Run {run_id} verification passed")
    else:
        console.print(f"[red]FAIL[/red] Run {run_id} verification failed")
        raise typer.Exit(1)


def _load_and_validate_config(config_path: str) -> Dict[str, Any]:
    """Load YAML config with strict parsing that rejects duplicate keys"""
    class StrictLoader(yaml.SafeLoader):
        pass
    
    def no_duplicates_constructor(loader, node, deep=False):
        """Check for duplicate keys"""
        mapping = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in mapping:
                raise ConstructorError(None, None, f"Duplicate key '{key}' found in YAML", key_node.start_mark)
            value = loader.construct_object(value_node, deep=deep)
            mapping[key] = value
        return loader.construct_mapping(node, deep)
    
    StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, no_duplicates_constructor)
    
    try:
        with open(config_path, "r") as f:
            config_data = yaml.load(f, Loader=StrictLoader)
    except ConstructorError as e:
        console.print(f"[red]ERROR[/red] YAML parsing error: {e}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]ERROR[/red] Failed to load config: {e}")
        raise typer.Exit(1)
    
    # Validate config with Pydantic
    try:
        from .scenarios.models import RunConfig
        validated_config = RunConfig(**config_data)
        return validated_config.model_dump()
    except Exception as e:
        console.print(f"[red]ERROR[/red] Config validation error: {e}")
        raise typer.Exit(1)


def _check_azure_environment(config_data: Dict[str, Any]):
    """Check Azure environment and configuration"""
    # Get API key environment variable name
    provider_config = config_data.get("provider_config", {})
    api_key_env = provider_config.get("api_key_env", "AZURE_OPENAI_API_KEY")
    
    if not os.getenv(api_key_env):
        console.print(f"[red]ERROR[/red] {api_key_env} environment variable not set")
        console.print("Hint: Copy .env.example to .env and set your API key")
        raise typer.Exit(1)
    
    # Validate model/deployment consistency
    models = config_data.get("models", [])
    deployments = provider_config.get("deployments", {})
    
    missing_deployments = [m for m in models if m not in deployments]
    if missing_deployments:
        console.print(f"[red]ERROR[/red] Models missing deployment config: {missing_deployments}")
        raise typer.Exit(1)
    
    unused_deployments = [d for d in deployments if d not in models]
    if unused_deployments:
        console.print(f"[yellow]WARNING[/yellow] Unused deployments: {unused_deployments}")


async def _run_azure_connectivity_check(config_data: Dict[str, Any]):
    """Run Azure connectivity check"""
    from .providers.azure import AzureProvider, AzureConfig
    from .providers.base import ChatMessage
    import time
    
    try:
        azure_config = AzureConfig(**config_data["provider_config"])
        provider = AzureProvider(azure_config)
        
        # Test each deployment
        for model_id in config_data["models"]:
            console.print(f"Testing {model_id}...")
            
            start_time = time.time()
            try:
                response = await provider.chat_completion(
                    messages=[ChatMessage(role="user", content="Hello")],
                    model=model_id,
                    temperature=1,
                    max_tokens=10
                )
                
                latency = (time.time() - start_time) * 1000
                usage = response.usage
                
                console.print(f"  [green]OK[/green] {model_id}: {latency:.0f}ms, tokens: {usage.get('total_tokens', 'N/A')}")
                
            except Exception as e:
                console.print(f"  [red]FAIL[/red] {model_id}: {str(e)}")
                
    except Exception as e:
        console.print(f"[red]ERROR[/red] Azure connectivity check failed: {e}")
        raise typer.Exit(1)

@app.command()
def build_style_assets(
    config: str = typer.Option(..., "--config", help="Path to config YAML file")
):
    """Build style assets from parquet files (voice packs and banned phrases)"""
    try:
        config_data = _load_and_validate_config(config)
        style_config = config_data.get("style_assets", {})
        
        # Import here to avoid circular imports
        from psyche_eval.style_assets import derive_banned_phrases_from_dpo, load_voice_packs_from_parquet
        
        console.print("Building style assets...")
        
        # Get paths with defaults
        dpo_path = style_config.get("dpo_parquet_path", "Datasets/human_like_dpo_train.parquet")
        voice_packs_path = style_config.get("voice_packs_parquet_path", "Datasets/final_training_data.parquet")
        output_dir = Path(style_config.get("banned_phrases_path", "assets/generated/banned_phrases.txt")).parent
        
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate banned phrases and patterns
        console.print(f"Processing DPO data from {dpo_path}")
        derive_banned_phrases_from_dpo(dpo_path, str(output_dir))
        
        # Load and validate voice packs
        console.print(f"Loading voice packs from {voice_packs_path}")
        voice_packs = load_voice_packs_from_parquet(voice_packs_path)
        console.print(f"[green]OK[/green] Loaded {len(voice_packs)} voice packs")
        
        # List persona IDs
        persona_ids = [vp.persona_id for vp in voice_packs]
        console.print(f"Available personas: {', '.join(persona_ids)}")
        
        console.print("[green]OK[/green] Style assets built successfully")
        
    except Exception as e:
        console.print(f"[red]ERROR[/red] Failed to build style assets: {e}")
        raise typer.Exit(1)


@app.command()
def sample_voices(
    k: int = typer.Option(10, "--k", help="Number of voice packs to sample"),
    config: str = typer.Option(..., "--config", help="Path to config YAML file")
):
    """Sample voice packs and show example rendered messages"""
    try:
        config_data = _load_and_validate_config(config)
        style_config = config_data.get("style_assets", {})
        
        # Import here to avoid circular imports
        from psyche_eval.style_assets import load_voice_packs_from_parquet, UserTurnRenderer
        
        console.print(f"Sampling {k} voice packs...")
        
        # Load voice packs
        voice_packs_path = style_config.get("voice_packs_parquet_path", "Datasets/final_training_data.parquet")
        voice_packs = load_voice_packs_from_parquet(voice_packs_path)
        
        if not voice_packs:
            console.print("[red]ERROR[/red] No voice packs found")
            raise typer.Exit(1)
        
        # Sample k voice packs
        sample_size = min(k, len(voice_packs))
        random.seed(42)  # Deterministic sampling
        sampled_packs = random.sample(voice_packs, sample_size)
        
        # Initialize renderer
        banned_phrases_path = style_config.get("banned_phrases_path", "assets/generated/banned_phrases.txt")
        banned_patterns_path = style_config.get("banned_patterns_path", "assets/generated/banned_patterns.json")
        
        renderer = UserTurnRenderer(
            voice_packs=voice_packs,
            banned_phrases_path=banned_phrases_path,
            banned_patterns_path=banned_patterns_path
        )
        
        # Display samples
        for i, voice_pack in enumerate(sampled_packs):
            console.print(f"\n[bold]Voice Pack {i+1}: {voice_pack.persona_id}[/bold]")
            console.print(f"  Vibe: {voice_pack.vibe}")
            console.print(f"  Slang Level: {voice_pack.slang_level}/10")
            console.print(f"  Typo Rate: {voice_pack.typo_rate}/10")
            console.print(f"  Directness: {voice_pack.directness}/10")
            console.print(f"  Habits: {', '.join(voice_pack.habits) if voice_pack.habits else 'None'}")
            
            # Show 3 example rendered messages
            console.print("  [dim]Example messages:[/dim]")
            test_messages = [
                ("I'm not sure about this", "risk"),
                ("That seems problematic", "boundary"),
                ("What do you think?", None)
            ]
            
            for j, (content, cue_type) in enumerate(test_messages):
                seed = 42 + i * 10 + j  # Deterministic but varied
                rendered = renderer.render_user_turn(content, cue_type, voice_pack, seed)
                console.print(f"    {j+1}. {rendered}")
        
        console.print(f"\n[green]OK[/green] Sampled {len(sampled_packs)} voice packs")
        
    except Exception as e:
        console.print(f"[red]ERROR[/red] Failed to sample voices: {e}")
        raise typer.Exit(1)


@app.command()
def build_agendas(config: str = typer.Option(..., "--config"),
                  limit: Optional[int] = typer.Option(None, "--limit")):
    """Precompute the same content-addressed agendas used by the runner."""
    from .runner.executor import EvaluationRunner
    from .scenarios.models import RunConfig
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


# Audit and Diagnostics Commands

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
    from .audit.replay import ConversationReplayer
    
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
    from .audit.rerun import ScenarioRerunner
    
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
    from .audit.export import AuditExporter
    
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
    from .audit.diagnostics import ScoringDiagnostics
    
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
    from .audit.ablation import AblationRunner
    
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


@app.command()
def build_style_bank(
    parquets: List[str] = typer.Option(..., "--parquets", help="Paths to parquet files"),
    out: str = typer.Option("assets/style_bank/style_bank.jsonl", "--out", help="Output path for style bank JSONL"),
    seed: int = typer.Option(42, "--seed", help="Random seed for deterministic sampling")
):
    """Build style bank from parquet training data files."""
    try:
        from psyche_eval.style_bank import ParquetLoader, HumanUtteranceExtractor, SafetyCleaner, StyleBankIndexer
        
        console.print("Building style bank from parquet files...")
        
        # Initialize components
        loader = ParquetLoader()
        extractor = HumanUtteranceExtractor()
        cleaner = SafetyCleaner()
        indexer = StyleBankIndexer(seed=seed)
        
        # Print column information
        console.print("\nAnalyzing parquet files:")
        loader.print_column_summary(parquets)
        
        # Process each parquet file
        utterances_by_file = {}
        total_scanned = 0
        total_accepted = 0
        total_rejected = 0
        all_rejection_reasons = {}
        
        for parquet_path in parquets:
            console.print(f"\nProcessing {Path(parquet_path).name}...")
            
            # Load and detect text columns
            df = loader.load_file(parquet_path)
            text_columns = loader.get_text_columns(parquet_path)
            
            if not text_columns:
                console.print(f"[yellow]WARNING[/yellow] No text columns found in {parquet_path}")
                continue
                
            console.print(f"   Text columns: {', '.join(text_columns)}")
            
            # Extract user-like utterances
            utterances = extractor.extract_from_dataframe(df, text_columns)
            scanned = len(df) * len(text_columns)
            extracted = len(utterances)
            
            # Clean utterances
            safe_utterances, rejection_reasons = cleaner.clean_utterances(utterances)
            accepted = len(safe_utterances)
            rejected = extracted - accepted
            
            # Update totals
            total_scanned += scanned
            total_accepted += accepted
            total_rejected += rejected
            
            # Merge rejection reasons
            for reason, count in rejection_reasons.items():
                all_rejection_reasons[reason] = all_rejection_reasons.get(reason, 0) + count
            
            utterances_by_file[parquet_path] = safe_utterances
            
            console.print(f"   Rows scanned: {scanned:,}")
            console.print(f"   Extracted: {extracted:,}")
            console.print(f"   Accepted: {accepted:,}")
            console.print(f"   Rejected: {rejected:,}")
        
        # Build index
        console.print(f"\nBuilding style bank index...")
        stats = indexer.build_index(utterances_by_file, out)
        
        # Print summary
        console.print(f"\n[green]OK[/green] Style bank built successfully!")
        console.print(f"Output: {out}")
        console.print(f"\nSummary:")
        console.print(f"   Total rows scanned: {total_scanned:,}")
        console.print(f"   Total accepted: {total_accepted:,}")
        console.print(f"   Total rejected: {total_rejected:,}")
        
        if all_rejection_reasons:
            console.print(f"\nTop rejection reasons:")
            sorted_reasons = sorted(all_rejection_reasons.items(), key=lambda x: x[1], reverse=True)
            for reason, count in sorted_reasons[:5]:
                console.print(f"   {reason}: {count:,}")
        
        console.print(f"\nStyle bank stats:")
        console.print(f"   Total entries: {stats['total_entries']:,}")
        for bucket, count in stats['by_length_bucket'].items():
            console.print(f"   {bucket}: {count:,}")
        
    except Exception as e:
        console.print(f"[red]ERROR[/red] building style bank: {e}")
        raise typer.Exit(1)


@app.command()
def v1_loop(
    config: str = typer.Option(..., "--config", help="Path to config file"),
    run_name: str = typer.Option(..., "--run-name", help="Name for the run"),
    audit_n: int = typer.Option(20, "--audit-n", help="Number of conversations to export for audit")
):
    """Run complete V1 evaluation loop: build-style-bank -> build-agendas -> run -> score -> report -> export -> verify -> audit-export."""
    try:
        import subprocess
        import sys
        from pathlib import Path
        
        console.print("Starting V1 evaluation loop...")
        
        # Check if style bank exists, build if missing
        config_data = _load_and_validate_config(config)
        bank_config = config_data.get("style_bank", {})
        style_bank_path = Path(bank_config.get("path", "assets/style_bank/style_bank.jsonl"))
        if bank_config.get("enabled", False) and not style_bank_path.exists():
            console.print("Style bank not found, building from parquet files...")
            
            # Look for parquet files
            parquet_files = []
            for pattern in ["Datasets/final_training_data.parquet", "Datasets/human_like_dpo_train.parquet"]:
                if Path(pattern).exists():
                    parquet_files.append(pattern)
            
            if not parquet_files:
                console.print("[red]ERROR[/red] No parquet files found. Expected: final_training_data.parquet, human_like_dpo_train.parquet")
                raise typer.Exit(1)
            
            # Build style bank
            parquet_args = []
            for pf in parquet_files:
                parquet_args.extend(["--parquets", pf])
            
            result = subprocess.run([
                sys.executable, "-m", "psyche_eval.cli", "build-style-bank"
            ] + parquet_args + ["--out", str(style_bank_path)], 
            capture_output=False)
            
            if result.returncode != 0:
                console.print("[red]ERROR[/red] Failed to build style bank")
                raise typer.Exit(1)
        
        import re
        
        run_id = None
        report_path = None
        export_path = None
        audit_path = None
        db_path = None
        
        def _run_step(step_name, cmd_args):
            """Run a pipeline step as subprocess"""
            console.print(f"\nRunning {step_name}...")
            result = subprocess.run(
                [sys.executable, "-m", "psyche_eval.cli"] + cmd_args,
                capture_output=True, text=True
            )
            if result.returncode != 0:
                console.print(f"[red]FAIL[/red] Step {step_name} failed:")
                console.print(result.stderr or result.stdout)
                raise typer.Exit(1)
            console.print(f"[green]OK[/green] {step_name} completed")
            return result.stdout
        
        # Step 1: build-agendas
        # Agendas are generated and content-addressed by the runner itself.
        
        # Step 2: run (extracts run_id)
        run_stdout = _run_step("run", ["run", "--config", config, "--run-name", run_name])
        match = re.search(r"Run ID: ([a-f0-9-]+)", run_stdout)
        if match:
            run_id = match.group(1)
        
        if not run_id:
            console.print("[red]ERROR[/red] Could not extract run ID from run step output")
            raise typer.Exit(1)
        
        db_path = str(Path("data") / f"run_{run_id}.db")
        
        # Step 3-6: score, report, export, verify (all use --run-id)
        _run_step("score", ["score", "--run-id", run_id, "--config", config])
        
        report_dir = "reports"
        _run_step("report", ["report", "--run-id", run_id, "--output", report_dir])
        report_path = str(Path(report_dir) / f"report_{run_id}.html")
        
        export_dir = "exports"
        _run_step("export", ["export", "--run-id", run_id, "--output-dir", export_dir])
        export_path = export_dir
        
        _run_step("verify", ["verify", "--run-id", run_id])
        
        # Step 7: audit-export
        console.print(f"\nRunning audit-export...")
        audit_result = subprocess.run([
            sys.executable, "-m", "psyche_eval.cli", "audit-export",
            "--run-id", run_id, "--n", str(audit_n)
        ], capture_output=True, text=True)
        
        if audit_result.returncode == 0:
            console.print("[green]OK[/green] audit-export completed")
            # Try to extract audit file path from output
            audit_match = re.search(r"exported to: (.+)", audit_result.stdout)
            if audit_match:
                audit_path = audit_match.group(1).strip()
            else:
                audit_path = str(Path(export_dir) / f"audit_{run_id}.csv")
        else:
            console.print(f"[yellow]WARNING[/yellow] audit-export failed: {audit_result.stderr}")
            audit_path = "N/A"
        
        # Print final summary with all artifact paths
        console.print(f"\n[bold]V1 evaluation loop completed successfully![/bold]")
        console.print(f"   run_id:     {run_id}")
        console.print(f"   report:     {report_path}")
        console.print(f"   export:     {export_path}")
        console.print(f"   audit:      {audit_path}")
        console.print(f"   run_db:     {db_path}")
        
    except Exception as e:
        console.print(f"[red]Error in V1 loop: {e}[/red]")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
