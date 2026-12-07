"""End-to-end V1 loop."""
import typer
from ._app import app, console
from .config import _load_and_validate_config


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
