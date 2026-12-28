"""The catalogue of glasses models: attributes, licences, descriptions and look-alikes.

The JSON file holds metadata only. The meshes stay outside the repository, at
``model_path(model, root)`` with their Habitat ``*.object_config.json`` next to them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

ATTRIBUTES = {
    "frame_colour": ("black", "brown", "tortoiseshell", "gold", "silver", "red", "blue", "clear",
                     "white"),
    "shape": ("rectangular", "round", "oval", "cat-eye", "aviator", "square"),
    "frame": ("full-rim", "half-rim", "rimless"),
    "lens": ("clear", "tinted"),
}
HSSD_LICENCE = "CC-BY-NC-4.0 (HSSD)"
OBJAVERSE_LICENCES = ("CC-BY-4.0", "CC0-1.0")
LICENCES = (HSSD_LICENCE, *OBJAVERSE_LICENCES)
TINT = "tint:"


class CatalogFormatError(ValueError):
    """A catalogue file does not match the record format."""


@dataclass
class GlassesModel:
    model_id: str
    source: str  # "hssd" | "objaverse" | "tint:<base id>"
    licence: str
    author: str
    url: str
    width_m: float  # width the model has in the simulator
    attributes: dict[str, str]
    checked: bool  # attributes checked on a render by the author


def description(m: GlassesModel) -> str:
    a = m.attributes
    noun = "sunglasses" if a["lens"] == "tinted" else "glasses"
    return f"the {a['frame_colour']} {a['shape']} {a['frame']} {noun}"


def model_path(m: GlassesModel, root: Path | str) -> Path:
    """The model's GLB under the glasses data folder."""
    folder = "tinted" if m.source.startswith(TINT) else m.source
    return Path(root) / folder / f"{m.model_id}.glb"


def _check(record: Any, position: int) -> GlassesModel:
    name = record.get("model_id") if isinstance(record, dict) else None
    where = f"model {name if name else f'number {position}'}"

    def fail(field: str, why: str):
        raise CatalogFormatError(f"{where}: {field} {why}")

    if not isinstance(record, dict):
        fail("record", "must be an object")
    expected = [f.name for f in fields(GlassesModel)]
    for key in expected:
        if key not in record:
            fail(key, "is missing")
    for key in record:
        if key not in expected:
            fail(key, "is not a known field")
    for key in ("model_id", "source", "licence", "author", "url"):
        if not isinstance(record[key], str) or not record[key]:
            fail(key, "must be a non-empty string")
    width = record["width_m"]
    if (isinstance(width, bool) or not isinstance(width, (int, float))
            or not math.isfinite(width) or width <= 0):
        fail("width_m", "must be a positive number")
    if not isinstance(record["checked"], bool):
        fail("checked", "must be true or false")
    attributes = record["attributes"]
    if not isinstance(attributes, dict):
        fail("attributes", "must be an object")
    for key, allowed in ATTRIBUTES.items():
        if key not in attributes:
            fail(f"attributes.{key}", "is missing")
        if attributes[key] not in allowed:
            fail(f"attributes.{key}", f"{attributes[key]!r} is not one of {allowed}")
    for key in attributes:
        if key not in ATTRIBUTES:
            fail(f"attributes.{key}", "is not a known attribute")
    source, licence = record["source"], record["licence"]
    if source not in ("hssd", "objaverse") and not source.startswith(TINT):
        fail("source", f"{source!r} is not hssd, objaverse or tint:<base id>")
    if licence not in LICENCES:
        fail("licence", f"{licence!r} is not one of {LICENCES}")
    if source == "hssd" and licence != HSSD_LICENCE:
        fail("licence", f"of an HSSD model must be {HSSD_LICENCE!r}")
    if source == "objaverse" and licence not in OBJAVERSE_LICENCES:
        fail("licence", f"of an Objaverse model must be one of {OBJAVERSE_LICENCES}")
    return GlassesModel(**{**record, "width_m": float(width)})


def _validate(records: list) -> list[GlassesModel]:
    models = [_check(record, i) for i, record in enumerate(records)]
    by_id: dict[str, GlassesModel] = {}
    for m in models:
        if m.model_id in by_id:
            raise CatalogFormatError(f"model {m.model_id}: model_id appears twice")
        by_id[m.model_id] = m
    for m in models:
        if not m.source.startswith(TINT):
            continue
        base = by_id.get(m.source[len(TINT):])
        if base is None or base.source.startswith(TINT):
            raise CatalogFormatError(
                f"model {m.model_id}: source {m.source!r} names no untinted model")
        for field in ("licence", "author"):
            if getattr(m, field) != getattr(base, field):
                raise CatalogFormatError(
                    f"model {m.model_id}: {field} differs from its base model {base.model_id}")
    return models


def load_catalog(path: Path | str) -> list[GlassesModel]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise CatalogFormatError("a catalogue is a list of models")
    return _validate(records)


def save_catalog(path: Path | str, models: Sequence[GlassesModel]) -> None:
    records = [asdict(m) for m in models]
    _validate(records)  # never write a file that would not load
    Path(path).write_text(json.dumps(records, indent=1, ensure_ascii=False) + "\n",
                          encoding="utf-8")


def distractors_for(target: GlassesModel, pool: Sequence[GlassesModel], k: int,
                    rng: Any) -> list[GlassesModel]:
    """Up to k models a description tells apart from the target, hardest look-alikes first.

    Models differing in exactly one attribute come before the others; the order within each
    group is random. ``rng`` is anything with ``random()``: ``random.Random`` or a numpy
    Generator.
    """
    others = [m for m in sorted(pool, key=lambda m: m.model_id)
              if description(m) != description(target)]

    def differences(m: GlassesModel) -> int:
        return sum(m.attributes[key] != target.attributes[key] for key in ATTRIBUTES)

    keyed = [(differences(m) > 1, rng.random(), i) for i, m in enumerate(others)]
    return [others[i] for _, _, i in sorted(keyed)[:k]]
