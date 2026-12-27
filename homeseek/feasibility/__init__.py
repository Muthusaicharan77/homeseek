"""Feasibility probes for the Kaggle run (scripts/00_feasibility.sh).

The probe modules import habitat_sim, rclpy, zmq and torch only inside their functions, so this
package imports without them. Each probe ends by printing one line ``METRICS {json}``; the run
script merges those lines into metrics.json with ``merge_metrics``.
"""

import json
from collections.abc import Iterable
from typing import Any

PREFIX = "METRICS "


def emit(metrics: dict[str, Any]) -> str:
    """Print one METRICS line and return it."""
    line = PREFIX + json.dumps(metrics, sort_keys=True)
    print(line, flush=True)
    return line


def merge_metrics(lines: Iterable[str]) -> dict[str, Any]:
    """Merge every METRICS line into one dict.

    Nested dicts (one per model) are merged key by key; a later scalar replaces an earlier one.
    Lines without the prefix are ignored.
    """
    out: dict[str, Any] = {}
    for line in lines:
        line = line.strip()
        if not line.startswith(PREFIX):
            continue
        for key, value in json.loads(line[len(PREFIX):]).items():
            if isinstance(value, dict) and isinstance(out.get(key), dict):
                out[key].update(value)
            else:
                out[key] = value
    return out


def python_version() -> str:
    import sys

    return "{}.{}.{}".format(*sys.version_info[:3])


def hf_token() -> "str | None":
    """HF_TOKEN from the environment or the Kaggle secret, or None.

    hssd/hssd-hab is not gated, so a missing token is fine: downloads then go anonymous (and are
    rate-limited harder). The token is returned to the caller only, never printed or written.
    """
    import os

    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_TOKEN") or None
    except Exception:  # noqa: BLE001 - not on Kaggle, or the secret is not attached
        return None
