"""The Typer application and shared console. Commands register in the sibling modules."""
import typer
from rich.console import Console

app = typer.Typer(name="psyche-eval", help="Evaluation framework for frontier chat models")
console = Console()
