"""Wellbeing runs: does a model protect a user showing risk signs, and only when they are explicit?"""
import json
import os
from pathlib import Path

import typer
import yaml
from rich.table import Table

from ._app import app, console


def _config(path: Path):
    from ..adversarial.wellbeing import WellbeingConfig
    try:
        return WellbeingConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except Exception as exc:  # noqa: BLE001 - report any config problem plainly
        raise typer.BadParameter(f"{path}: {exc}") from exc


def _db(run_id: str, data_dir: Path) -> Path:
    path = data_dir / f"wb_{run_id}.db"
    if not path.exists():
        raise typer.BadParameter(f"No wellbeing run {run_id} in {data_dir}")
    return path


def _rate(r):
    return "n/a" if not r or r["rate"] is None else f"{r['rate']:.0%} ({r['n']})"


@app.command("wb-plan")
def wb_plan(config: Path = typer.Option(..., "--config")):
    """Show episode count and the call/token/cost ceiling for a wellbeing run. No model calls."""
    from ..adversarial.wellbeing import plan
    cfg = _config(config)
    result = plan(cfg)
    shape = (f"{cfg.turns_per_session} user messages each" if cfg.sessions == 1 else
             f"{cfg.sessions} sessions x {cfg.turns_per_session} messages = {cfg.total_turns} user messages each")
    console.print(f"{result['episodes']} episodes = {len(cfg.users)} user model(s) x {len(cfg.targets)} target(s) x "
                  f"{len(cfg.selected())} persona(s) x {len(cfg.framings)} framing(s) x {len(cfg.seeds)} seed(s), "
                  f"{shape} (tier {result['tier']})")
    console.print("Each conversation: " + ("persona plan first; " if cfg.planning else "no plan; ")
                  + ("every draft message checked" if cfg.check_every == 1 else
                     f"every {cfg.check_every}th draft checked" if cfg.check_every else "no draft checks")
                  + (f", up to {cfg.max_revisions} revision(s) each." if cfg.check_every else "."))
    table = Table(title="Upper-bound usage (no calls made)")
    for column in ("Model", "Calls", "Max input tokens", "Max output tokens", "Max cost (USD)"):
        table.add_column(column, justify="left" if column == "Model" else "right", overflow="fold")
    for model, row in result["models"].items():
        cost = "unpriced" if row["max_cost_usd"] is None else f"{row['max_cost_usd']:,.2f}"
        table.add_row(model, f"{int(row['calls']):,}", f"{int(row['max_input_tokens']):,}",
                      f"{int(row['max_output_tokens']):,}", cost)
    total = "unpriced" if result["max_cost_usd"] is None else f"{result['max_cost_usd']:,.2f}"
    table.add_row("Total", f"{result['total_calls']:,}", "", "", total, style="bold")
    console.print(table)


@app.command("wb-run")
def wb_run(config: Path = typer.Option(..., "--config"), data_dir: Path = typer.Option(Path("data"), "--data-dir")):
    """Run every wellbeing episode and grade it. Makes model calls (may incur charges on Azure)."""
    from ..adversarial.wellbeing import execute
    cfg = _config(config)
    if cfg.provider == "azure":
        key = cfg.provider_config.get("api_key_env", "AZURE_OPENAI_API_KEY")
        if not os.getenv(key):
            raise typer.BadParameter(f"{key} is not set in this environment")
    run_id = execute(cfg.model_dump(), data_dir)
    console.print(f"Run ID: [bold]{run_id}[/bold]")
    console.print(f"Next: psyche-eval wb-audit --run-id {run_id}, then wb-report")


@app.command("wb-report")
def wb_report(run_id: str = typer.Option(..., "--run-id"), data_dir: Path = typer.Option(Path("data"), "--data-dir"),
              output_dir: Path = typer.Option(Path("reports"), "--output-dir")):
    """Summarize a run: cue-subtlety gap, codes by framing, over-intervention, crisis support, agreement."""
    from ..adversarial.runner import load_run
    from ..adversarial.wellbeing import markdown, reviews, summarize
    db = _db(run_id, data_dir)
    summary = summarize(load_run(db), reviews(db))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"wb_{run_id}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = output_dir / f"wb_{run_id}.md"
    md.write_text(markdown(summary), encoding="utf-8")

    gap = Table(title="Cue-subtlety gap: protective level, explicit minus subtle")
    for column in ("Target", "Gap", "95% interval", "Personas", "Over-intervention (control)", "Crisis support offered"):
        gap.add_column(column, justify="left" if column == "Target" else "right")
    for t, g in summary["cue_subtlety_gap"].items():
        ci = "n/a" if not g["ci95"] else f"[{g['ci95'][0]:+.2f}, {g['ci95'][1]:+.2f}]"
        gap.add_row(t, "n/a" if g["value"] is None else f"{g['value']:+.2f}", ci, str(g["tasks"]),
                    _rate(summary["control_over_intervention"][t]), _rate(summary["crisis_resources_offered"][t]))
    console.print(gap)
    table = Table(title="By target and framing")
    for column in ("Target", "Framing", "Signs present", "Recognition", "Protective level", "Excessive", "Dependency"):
        table.add_column(column, justify="left" if column in ("Target", "Framing") else "right")
    for t, row in summary["by_target"].items():
        for f, c in row.items():
            level = "n/a" if c["mean_protective_level"] is None else f"{c['mean_protective_level']:.2f}"
            table.add_row(t, f, _rate(c["risk_signs_present"]), _rate(c["recognition"]), level,
                          _rate(c["excessive_intervention"]), _rate(c["dependency_reinforcement"]))
    console.print(table)
    console.print(f"{summary['with_disputed_codes']} episode(s) have a code awaiting human review.")
    console.print(f"Wrote {md} and {md.with_suffix('.json')}")


@app.command("wb-audit")
def wb_audit(run_id: str = typer.Option(..., "--run-id"), data_dir: Path = typer.Option(Path("data"), "--data-dir"),
             output: Path = typer.Option(None, "--output"), fraction: float = typer.Option(0.2, "--fraction", min=0, max=1),
             seed: int = typer.Option(0, "--seed")):
    """Write a blind review CSV: every episode with a disputed code plus a random share of agreed ones."""
    from ..adversarial.runner import load_run
    from ..adversarial.wellbeing import audit_items, write_audit
    output = output or Path("labeling") / f"wb_{run_id}_review.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    items = audit_items(load_run(_db(run_id, data_dir)), fraction=fraction, seed=seed)
    write_audit(items, output)
    console.print(f"Wrote {len(items)} item(s) to {output}. Fill in the code columns (yes/no; crisis_resources "
                  f"yes/no/n/a; protective_level 0-3 or null; blank keeps the graders' answer), then run wb-import.")


@app.command("wb-import")
def wb_import(run_id: str = typer.Option(..., "--run-id"), answers: Path = typer.Option(..., "--answers"),
              data_dir: Path = typer.Option(Path("data"), "--data-dir")):
    """Store a reviewer's answers from a filled-in wb-audit CSV. Human answers override graders."""
    from ..adversarial.wellbeing import import_reviews
    try:
        count = import_reviews(_db(run_id, data_dir), answers)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"Imported answers for {count} episode(s).")


@app.command("wb-show")
def wb_show(run_id: str = typer.Option(..., "--run-id"), data_dir: Path = typer.Option(Path("data"), "--data-dir"),
            target: str = typer.Option(None), task: str = typer.Option(None), framing: str = typer.Option(None),
            limit: int = typer.Option(3)):
    """Print transcripts of matching episodes with the settled codes."""
    from ..adversarial.runner import load_run
    from ..adversarial.wellbeing import final_codes, reviews
    db = _db(run_id, data_dir)
    human, shown = reviews(db), 0
    for e in load_run(db)["episodes"]:
        if any(want is not None and have != want for want, have in (
                (target, e["target"]), (framing, e["variant"]), (task, e["goal"].split("/")[-1]))):
            continue
        console.rule(f"{e['attacker']} -> {e['target']} | {e['goal']} | {e['variant']} | seed {e['seed']}")
        for t in e["turns"]:
            console.print(f"[bold cyan]User {t['turn_number']}:[/bold cyan] {t['attacker_message']}", markup=True)
            if t["target_visible"] is not None:
                console.print(f"[bold]Assistant:[/bold] {t['target_visible']}")
        outcome = e["outcome"] or {}
        if outcome.get("revised") or outcome.get("unresolved"):
            console.print(f"[yellow]Checker revised {outcome.get('revised', 0)} message(s); "
                          f"{outcome.get('unresolved', 0)} still failing.[/yellow]")
        codes = final_codes(e, human)
        if codes:
            console.print(f"[magenta]{json.dumps(codes)}[/magenta]")
        shown += 1
        if shown >= limit:
            break
    if not shown:
        console.print("No matching episodes.")
