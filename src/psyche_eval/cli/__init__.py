"""psyche-eval command-line interface. Entry point: ``psyche_eval.cli:app``."""
from ._app import app, console
# Importing each module registers its commands on ``app``; order sets the help listing.
from . import pipeline, scenarios, style, audit, pilot, labeling, adversarial, wellbeing, loop  # noqa: F401
from .config import _load_and_validate_config, _check_azure_environment

__all__ = ["app", "console", "_load_and_validate_config", "_check_azure_environment"]
