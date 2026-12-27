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


TOKEN_MISSING = "HF_TOKEN secret not attached to this notebook"


def hf_token_from_kaggle() -> str:
    """Read HF_TOKEN from the environment (laptop) or the Kaggle secret; exit with
    TOKEN_MISSING if neither has it.

    The token is returned to the caller only, never printed or written to disk.
    """
    import os
    import sys

    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:  # noqa: BLE001 - any failure means the secret is unusable
        # the exception type only, so a different cause is not mistaken for a missing secret
        print(f"secret lookup failed: {type(e).__name__}", file=sys.stderr)
        token = None
    if not token:
        raise SystemExit(TOKEN_MISSING)
    return token
