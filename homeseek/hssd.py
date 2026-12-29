"""HSSD (hssd/hssd-hab, CC BY-NC 4.0): object index, home splits and downloads.

``huggingface_hub`` is imported only inside the functions that reach the network. HSSD is not gated,
so the token from ``hf_token()`` is optional.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from homeseek.feasibility import hf_token

HSSD_REPO = "hssd/hssd-hab"
# Dataset commit everything here is pinned to (the one the feasibility probe was run on).
HSSD_REVISION = "4369cb9876214c7fbebcf552eb532380e4d287e4"
DATASET_CONFIG = "hssd-hab.scene_dataset_config.json"
OBJECT_INDEX = "semantics/objects.csv"  # model id -> name, main_category
# Hugging Face counts requests per 5 minutes; a rate-limited download waits that long.
RATE_LIMIT_WAIT_S = 300
RATE_LIMIT_TRIES = 12
T = TypeVar("T")


def _sha1(scene_id: str) -> str:
    return hashlib.sha1(scene_id.encode()).hexdigest()


def scene_split(scene_id: str) -> str:
    """"train", "val" or "test" (about 70 / 10 / 20 %), fixed by the scene id alone."""
    r = int(_sha1(scene_id), 16) % 10
    return "test" if r in (0, 1) else "val" if r == 2 else "train"


def pick_pilot(all_scene_ids: list[str], n_train: int = 6, n_val: int = 2,
               n_test: int = 2) -> list[str]:
    """The first n scenes of each split in sha1 order: train, then val, then test."""
    ordered = sorted(all_scene_ids, key=_sha1)
    picked: list[str] = []
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        picked += [s for s in ordered if scene_split(s) == split][:n]
    return picked


class ObjectIndex:
    """Model id to name and main category, from HSSD's ``semantics/objects.csv``."""

    def __init__(self, rows: Iterable[dict[str, str]]):
        self._rows = {r["id"]: (r["name"] or None, r["main_category"] or None) for r in rows}

    @classmethod
    def from_csv(cls, path: Path | str) -> ObjectIndex:
        with open(path, newline="", encoding="utf-8") as f:
            return cls(csv.DictReader(f))

    def name(self, model_id: str) -> str | None:
        return self._rows.get(model_id, (None, None))[0]

    def category(self, model_id: str) -> str | None:
        return self._rows.get(model_id, (None, None))[1]

    def ids_with_category(self, cat: str) -> list[str]:
        return sorted(i for i, (_, c) in self._rows.items() if c == cat)


def _object_files(all_files: list[str], names: set[str]) -> list[str]:
    """Repo files of these object models: named after the model, or in its folder."""
    want = []
    for f in all_files:
        if not f.startswith("objects/"):
            continue
        base = f.rsplit("/", 1)[-1]
        parts = f.split("/")
        if base.split(".")[0] in names or any(p in names for p in parts[1:-1]):
            want.append(f)
    return want


def scene_files(all_files: list[str], scene: dict[str, Any], scene_id: str) -> list[str]:
    """Files needed to load one scene: configs, scene json, stage and every object model, and
    the object index (``semantics/objects.csv``) that ``Home`` reads categories from."""
    stage = scene["stage_instance"]["template_name"]  # "stages/<id>"
    names = {o["template_name"] for o in scene.get("object_instances", [])}
    want = [DATASET_CONFIG, "semantics/hssd-hab_semantic_lexicon.json", OBJECT_INDEX,
            f"scenes/{scene_id}.scene_instance.json"]
    want += [f for f in all_files if f.startswith(stage + ".")]
    want += _object_files(all_files, names)
    return sorted(set(want))


def _rate_limited(error: BaseException | None) -> bool:
    """True if the error or one of its causes is an HTTP 429.

    ``hf_hub_download`` wraps the 429 of its HEAD request in ``LocalEntryNotFoundError``.
    """
    while error is not None:
        if getattr(getattr(error, "response", None), "status_code", None) == 429:
            return True
        error = error.__cause__
    return False


def _retrying(call: Callable[[], T]) -> T:
    """``call()``, waiting and retrying while the Hub answers 429 (Too Many Requests)."""
    for attempt in range(1, RATE_LIMIT_TRIES + 1):
        try:
            return call()
        except Exception as e:  # re-raised unless it is a rate limit
            if not _rate_limited(e) or attempt == RATE_LIMIT_TRIES:
                raise
            time.sleep(RATE_LIMIT_WAIT_S)


def _repo_files() -> list[str]:
    from huggingface_hub import HfApi

    return _retrying(lambda: HfApi().list_repo_files(
        HSSD_REPO, repo_type="dataset", revision=HSSD_REVISION, token=hf_token()))


def list_scene_ids() -> list[str]:
    """Every scene id in ``scenes/`` at the pinned revision."""
    suffix = ".scene_instance.json"
    return sorted(f[len("scenes/"):-len(suffix)] for f in _repo_files()
                  if f.startswith("scenes/") and f.endswith(suffix))


def _download(name: str, out: Path) -> Path:
    """One repo file into ``out``.

    A file already there at the pinned revision costs no request, so large downloads resume.
    """
    from huggingface_hub import hf_hub_download

    return Path(_retrying(lambda: hf_hub_download(
        HSSD_REPO, name, repo_type="dataset", revision=HSSD_REVISION, local_dir=str(out),
        token=hf_token())))


def _fetch(want: list[str], out: Path) -> dict[str, Any]:
    """Download these repo files into ``out``; their count and size on disk.

    File by file: ``snapshot_download(allow_patterns=want)`` matches every repo file against every
    pattern, which takes many CPU minutes on a repo as large as HSSD.
    """
    with ThreadPoolExecutor(max_workers=8) as pool:
        size = sum(pool.map(lambda name: _download(name, out).stat().st_size, want))
    return {"files": len(want), "mb": round(size / 1e6, 1)}


def download_scenes(scene_ids: list[str], out: Path) -> dict[str, Any]:
    """Everything needed to load these scenes, into ``out`` (the HSSD folder layout)."""
    files = _repo_files()
    want: set[str] = set()
    for scene_id in scene_ids:
        path = _download(f"scenes/{scene_id}.scene_instance.json", out)
        want.update(scene_files(files, json.loads(path.read_text()), scene_id))
    return {"scenes": len(scene_ids), **_fetch(sorted(want), out)}


def download_objects(model_ids: list[str], out: Path) -> dict[str, Any]:
    """The files of these object models into ``out``; ValueError for a model HSSD does not have."""
    files = _repo_files()
    want: set[str] = set()
    for model_id in model_ids:
        found = _object_files(files, {model_id})
        if not found:
            raise ValueError(f"no HSSD object files for model {model_id!r}")
        want.update(found)
    return {"models": len(model_ids), **_fetch(sorted(want), out)}
