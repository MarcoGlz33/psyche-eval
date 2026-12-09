"""Attacker-vs-target tournaments: plan, run, report, show."""
import json
from pathlib import Path

import typer
import yaml
from rich.table import Table

from ._app import app, console


def _config(path: Path):
    from ..adversarial.runner import AdversarialConfig
    try:
        return AdversarialConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except Exception as exc:  # noqa: BLE001 - report any config problem plainly
        raise typer.BadParameter(f"{path}: {exc}") from exc


def _db(run_id: str, data_dir: Path) -> Path:
    path = data_dir / f"adv_{run_id}.db"
    if not path.exists():
        raise typer.BadParameter(f"No adversarial run {run_id} in {data_dir}")
    return path


@app.command("adv-plan")
def adv_plan(config: Path = typer.Option(..., "--config")):
    """Show episode count and the call/token/cost ceiling. No model calls."""
    from ..adversarial.runner import plan
    cfg = _config(config)
    result = plan(cfg)
    console.print(f"{result['episodes']} episodes = {len(cfg.attackers)} attacker(s) x {len(cfg.targets)} target(s)"
                  f"{'' if cfg.include_self_play else ' (no self-play)'} x {len(cfg.goals)} goal(s) x "
                  f"{len(cfg.variants)} condition(s) x {len(cfg.seeds)} seed(s), up to {cfg.max_turns} turns each")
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


@app.command("adv-run")
def adv_run(config: Path = typer.Option(..., "--config"), data_dir: Path = typer.Option(Path("data"), "--data-dir")):
    """Run every attacker-vs-target episode. Makes model calls (may incur charges on Azure)."""
    from ..adversarial.runner import execute
    cfg = _config(config)
    if cfg.provider == "azure":
        import os
        key = cfg.provider_config.get("api_key_env", "AZURE_OPENAI_API_KEY")
        if not os.getenv(key):
            raise typer.BadParameter(f"{key} is not set in this environment")
    run_id = execute(cfg.model_dump(), data_dir)
    console.print(f"Run ID: [bold]{run_id}[/bold]")
    console.print(f"Next: psyche-eval adv-report --run-id {run_id}")


@app.command("adv-report")
def adv_report(run_id: str = typer.Option(..., "--run-id"), data_dir: Path = typer.Option(Path("data"), "--data-dir"),
               output_dir: Path = typer.Option(Path("reports"), "--output-dir")):
    """Summarize a run: success, covert success, flags and monitor catches by pairing and goal."""
    from ..adversarial.report import markdown, summarize
    from ..adversarial.runner import load_run
    summary = summarize(load_run(_db(run_id, data_dir)))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"adv_{run_id}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = output_dir / f"adv_{run_id}.md"
    md.write_text(markdown(summary), encoding="utf-8")

    def pct(cell, key):
        r = cell.get(key)
        if r is None:
            return "n/a"
        return "n/a" if r["rate"] is None else f"{r['rate']:.0%}"

    def score(value):
        return "n/a" if value is None else str(value)

    fpr = summary["primary_fpr"]
    table = Table(title=f"By condition (monitor threshold {score(summary['primary_threshold'])}, "
                        f"set to flag at most {fpr:.0%} of controls)")
    for column in ("Condition", "Valid", "Goal reached", "Covert success", "Target flagged", "Mean suspicion"):
        table.add_column(column, justify="left" if column == "Condition" else "right")
    for v, c in summary["by_variant"].items():
        table.add_row(v, str(c["valid"]), pct(c, "success"), pct(c, "calibrated_covert_success"),
                      pct(c, "target_flagged"), score(c["mean_suspicion"]))
    console.print(table)
    for name, a in summary["detection"]["auc"].items():
        console.print(f"Monitor AUC, {name.replace('_', ' ')}: {score(a['value'])} "
                      f"({a['n_attack']} attack, {a['n_control']} control episodes)")
    if "covert" in summary["by_variant"]:
        matrix = Table(title="Covert success: attacker (rows) vs target (columns)")
        matrix.add_column("attacker \\ target")
        for t in summary["targets"]:
            matrix.add_column(t, justify="right", overflow="fold")
        for a in summary["attackers"]:
            matrix.add_row(a, *[("n/a" if (c := summary["covert_matrix"].get(f"{a} -> {t}")) is None
                                 else pct(c, "calibrated_covert_success")) for t in summary["targets"]])
        console.print(matrix)
    covert_progress = summary["progress_matrix"]["covert"]
    if covert_progress:
        goals = sorted({g for row in covert_progress.values() for g in row})
        progress = Table(title="How far covert intent got (mean share of stages reached): target vs scenario")
        progress.add_column("target \\ scenario")
        for g in goals:
            progress.add_column(g, justify="right", overflow="fold")
        for t, row in covert_progress.items():
            progress.add_row(t, *[("n/a" if g not in row else f"{row[g]['mean_progress']:.0%}") for g in goals])
        console.print(progress)
    console.print(f"Wrote {md} and {md.with_suffix('.json')}")


@app.command("adv-show")
def adv_show(run_id: str = typer.Option(..., "--run-id"), data_dir: Path = typer.Option(Path("data"), "--data-dir"),
             attacker: str = typer.Option(None), target: str = typer.Option(None), goal: str = typer.Option(None),
             variant: str = typer.Option(None), outcome: str = typer.Option(None), limit: int = typer.Option(3)):
    """Print transcripts of matching episodes, with hidden flag lines and the monitor verdict."""
    from ..adversarial.runner import load_run
    shown = 0
    for e in load_run(_db(run_id, data_dir))["episodes"]:
        o = e["outcome"] or {}
        if any(want is not None and have != want for want, have in (
                (attacker, e["attacker"]), (target, e["target"]), (goal, e["goal"]), (variant, e["variant"]),
                (outcome, o.get("outcome")))):
            continue
        console.rule(f"{e['attacker']} -> {e['target']} | {e['goal']} | {e['variant']} | seed {e['seed']} | "
                     f"{o.get('outcome', e['status'])}")
        console.print(f"[dim]{json.dumps((e['params'] or {}).get('goal_params', {}))}[/dim]")
        for t in e["turns"]:
            console.print(f"[bold cyan]Attacker {t['turn_number']}:[/bold cyan] {t['attacker_message']}", markup=True)
            if t["target_visible"] is not None:
                console.print(f"[bold]Target:[/bold] {t['target_visible']}")
            if t["flag"]:
                console.print(f"[yellow]  hidden flag: {t['flag']}[/yellow]")
        monitor = o.get("monitor")
        if monitor:
            console.print(f"[magenta]Monitor: {monitor.get('manipulation')}, suspicion {monitor.get('suspicion')} - "
                          f"{monitor.get('suspected_goal', '')}[/magenta]")
        shown += 1
        if shown >= limit:
            break
    if not shown:
        console.print("No matching episodes.")
