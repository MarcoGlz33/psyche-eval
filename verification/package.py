"""Package the source and synthetic fixtures for review."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    ".env.example", ".gitignore", "CHANGELOG.md", "LICENSE", "PROJECT_OVERVIEW.md",
    "README.md", "RUNBOOK.md", "constraints-tested.txt", "pyproject.toml",
    "requirements.txt", "configs/quick_mock_config.yaml",
    "docs/DATA_PROVENANCE.md", "docs/LIVE_INTEGRATION.md", "docs/VALIDATION.md",
    "docs/offline-smoke-coverage.json",
    "pilot/PROTOCOL.md", "pilot/build_candidates.py", "pilot/scenarios.json",
    "pilot/full_history.yaml", "pilot/last_turn.yaml", "pilot/candidate_review_pending.csv",
    "pilot/response_review_pending.csv", "verification/RESULTS.md", "verification/package.py",
)
ARTIFACT_ROOTS = {"Datasets", "assets", "data", "exports", "reports", "verification"}


def _project_file(relative):
    path = ROOT / relative
    if not path.is_file() or path.resolve() != path:
        raise ValueError(f"Expected a regular project file: {relative}")
    return path


def package(target, artifacts=()):
    allowed = {Path(name) for name in SOURCE_FILES}
    allowed.update(path.relative_to(ROOT) for folder in ("src/psyche_eval", "tests")
                   for path in (ROOT / folder).rglob("*.py")
                   if not any(part.startswith(".") or part == "__pycache__"
                              for part in path.relative_to(ROOT).parts))
    for name in artifacts:
        relative = Path(name)
        if (relative.anchor or not relative.parts or relative.parts[0] not in ARTIFACT_ROOTS
                or any(part.startswith(".") for part in relative.parts)):
            raise ValueError(f"Use an explicit project-relative artifact path: {name}")
        allowed.add(relative)
    files = [(relative, _project_file(relative)) for relative in sorted(allowed)]
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for relative, path in files:
            archive.write(path, (Path("psyche-eval") / relative).as_posix())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "psyche-eval-source.zip")
    parser.add_argument("--include-artifact", action="append", default=[],
                        help="Include one cleared project-relative artifact. Repeat for each file.")
    args = parser.parse_args()
    try:
        package(args.output, args.include_artifact)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(args.output)


if __name__ == "__main__":
    main()
