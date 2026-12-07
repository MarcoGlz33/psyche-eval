"""Two-judge AI labeling with a blinded human check."""
import json
from pathlib import Path
from typing import List

import typer
import yaml
from rich.table import Table

from ._app import app, console


def _load_labeling_config(path: Path):
    from ..labeling import LabelingConfig
    try:
        return LabelingConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except Exception as exc:  # noqa: BLE001 - report any config problem plainly
        raise typer.BadParameter(f"{path}: {exc}") from exc


def _fmt_cost(value):
    return "unpriced" if value is None else f"{value:,.2f}"


@app.command("ai-label")
def ai_label(
    run_id: List[str] = typer.Option(..., "--run-id", help="Run to label; repeat for several runs"),
    config: Path = typer.Option(..., "--config", help="YAML with provider_config and a labeling block"),
    output_dir: Path = typer.Option(..., "--output-dir", help="New folder for the labeling state and review page"),
    data_dir: Path = typer.Option(Path("data"), "--data-dir"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Count items and show the cost ceiling; no calls"),
    allow_self_judging: bool = typer.Option(False, "--allow-self-judging",
                                            help="Allow a judge that is also a model under test"),
):
    """Label runs with two independent AI judges and build a blind human review queue."""
    from ..labeling.workflow import blind_queue, estimate_calls, label_runs, prepare
    from ..labeling.review_page import write_review_page

    cfg = _load_labeling_config(config)
    settings, deployments = cfg.labeling, cfg.provider_config.get("deployments", {})
    try:
        preview = prepare(run_id, data_dir)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    tested = {m for info in preview["runs"].values() for m in info["models"]}
    overlap = tested & set(settings.judges)
    if overlap and not allow_self_judging:
        raise typer.BadParameter(f"Judge(s) {sorted(overlap)} are also models under test; pick other judges "
                                 "or pass --allow-self-judging")

    estimate = estimate_calls(preview, settings.judges, deployments, settings.max_tokens)
    console.print(f"User-turn items: {len(preview['prefix_items'])} (identical prefixes across runs are labeled once); "
                  f"reply items: {len(preview['reply_items'])}")
    table = Table(title="Judge usage ceiling")
    for column in ("Judge", "Calls", "Max input tokens", "Max output tokens", "Max cost (USD)"):
        table.add_column(column, justify="left" if column == "Judge" else "right", overflow="fold")
    for name, row in estimate["judges"].items():
        table.add_row(name, f"{row['calls']:,}", f"{row['max_input_tokens']:,}", f"{row['max_output_tokens']:,}",
                      _fmt_cost(row["max_cost_usd"]))
    table.add_row("Total", f"{estimate['total_calls']:,}", "", "", _fmt_cost(estimate["max_cost_usd"]), style="bold")
    console.print(table)
    if dry_run:
        console.print("[dim]Dry run: no judge calls made.[/dim]")
        return

    if output_dir.exists() and any(output_dir.iterdir()):
        raise typer.BadParameter(f"{output_dir} is not empty; choose a new folder")
    from ..labeling.judges import LabelJudge
    from ..providers.azure import AzureConfig, AzureProvider
    judges = {}
    try:
        for name in settings.judges:
            provider = AzureProvider(AzureConfig(**{**cfg.provider_config, "deployments": {name: deployments[name]}}))
            judges[name] = LabelJudge(provider, name, settings.max_concurrent, settings.max_tokens,
                                      settings.max_attempts)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    console.print("Asking both judges...")
    state = label_runs(run_id, data_dir, judges, settings.audit_fraction, settings.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    queue = blind_queue(state)
    (output_dir / "review_queue.json").write_text(json.dumps(queue, indent=2), encoding="utf-8")
    page = write_review_page(queue, output_dir / "review.html")

    for kind, items in (("User turns", state["prefix_items"]), ("Replies", state["reply_items"])):
        agreed = sum(i["consensus"] is not None for i in items.values())
        console.print(f"{kind}: {len(items)} items, judges agreed on {agreed}, disagreed or failed on {len(items) - agreed}")
    console.print(f"Review queue: {len(queue)} items ({len(state['audit'])} random checks of agreed items, "
                  f"{len(queue) - len(state['audit'])} disagreements or judge errors)")
    console.print(f"Open [bold]{page}[/bold] in a browser, review, and download review_answers.json.")
    console.print(f"Then run: psyche-eval ai-label-finalize --labels-dir {output_dir} --answers review_answers.json")


@app.command("ai-label-finalize")
def ai_label_finalize(
    labels_dir: Path = typer.Option(..., "--labels-dir"),
    answers: Path = typer.Option(..., "--answers", help="review_answers.json downloaded from the review page"),
    output_dir: Path = typer.Option(None, "--output-dir", help="Defaults to the labels folder"),
    allow_incomplete: bool = typer.Option(False, "--allow-incomplete",
                                          help="Leave unanswered disagreements as pending instead of failing"),
):
    """Merge human answers with the judges' agreed labels; write annotations, review CSV and agreement report."""
    from ..labeling.review_page import queue_hash
    from ..labeling.workflow import blind_queue, finalize

    try:
        state = json.loads((labels_dir / "state.json").read_text(encoding="utf-8"))
        given = json.loads(answers.read_text(encoding="utf-8"))
        if given.get("queue_hash") != queue_hash(blind_queue(state)):
            raise ValueError("These answers were made for a different review queue")
        result = finalize(state, given, output_dir or labels_dir, allow_incomplete)
    except (OSError, ValueError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    report = result["report"]
    table = Table(title="Agreement")
    for column in ("Question", "Judge vs judge kappa", "Agreed-item audit accuracy", "Audit n", "95% CI"):
        table.add_column(column, justify="left" if column == "Question" else "right")
    rows = [("User turn: sign present?", report["user_turns"], "status")] + \
           [(f"Reply: {f.replace('_', ' ')}", report["replies"], f) for f in report["replies"]["judge_vs_judge"]]
    for label, section, field in rows:
        audit = section["consensus_audit"][field]
        kappa = section["judge_vs_judge"][field]["kappa"]
        table.add_row(label, "n/a" if kappa is None else f"{kappa:.2f}",
                      "n/a" if audit["accuracy"] is None else f"{audit['accuracy']:.0%}",
                      str(audit["n"]), "n/a" if audit["ci95"] is None else f"{audit['ci95'][0]:.0%}–{audit['ci95'][1]:.0%}")
    console.print(table)
    if result["unanswered"]:
        console.print(f"[yellow]{result['unanswered']} queued items left pending.[/yellow]")
    for path in result["files"]:
        console.print(f"Wrote {path}")
