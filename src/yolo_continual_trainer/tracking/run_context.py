import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunContext:
    run_dir: Path
    config_path: Path


def create_run_context(
    run_root: Path,
    stage: str,
    run_name: str,
    config: dict[str, Any],
) -> RunContext:
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_dir = run_root / stage / f"{timestamp}-{run_name}"
    run_dir.mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return RunContext(run_dir=run_dir, config_path=config_path)
