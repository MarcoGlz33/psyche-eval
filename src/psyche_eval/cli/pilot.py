"""Pilot review templates and history-contrast analysis."""
import typer
import json
from pathlib import Path
from ._app import app, console


@app.command("pilot-response-template")
def pilot_response_template(
    full_db: Path = typer.Option(...),
    last_db: Path = typer.Option(...),
    output: Path = typer.Option(...),
):
    """Write a transcript-bound CSV for pilot response reviewers."""
    from ..scoring.pilot import export_response_reviews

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
    from ..scoring.pilot import analyze_history

    try:
        analysis = analyze_history(full_db, last_db, full_labels, last_labels, response_reviews)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(analysis, stream, indent=2)
            stream.write("\n")
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"Pilot analysis written to {output}")
