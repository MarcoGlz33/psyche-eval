"""Style asset, voice pack and style bank builders."""
import typer
from pathlib import Path
import random
from typing import List
from ._app import app, console
from .config import _load_and_validate_config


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
