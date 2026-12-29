"""Episode records and their strict JSONL form (one episode per line).

Every position and yaw is in the project world frame (ROS REP-103): x forward / east, y left /
north, z up, metres; yaw about +z, counter-clockwise from +x, radians. Object positions are
(x, y, z) with the height on z; human waypoints and the start pose are on the floor (x, y).
Episode generators convert Habitat coordinates with `homeseek.geometry.habitat_to_world` and
`habitat_quat_to_yaw` before writing.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

SPLITS = ("train", "val", "test")
_TRIGGER = re.compile(r"after_first_seen|step:[0-9]+")


class EpisodeFormatError(ValueError):
    """An episode file does not match the record format."""


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float


@dataclass
class ObjectPlacement:
    instance_id: str
    model_id: str
    category: str
    description: str
    position: tuple[float, float, float]
    yaw: float


@dataclass
class MoveEvent:
    trigger: str  # "after_first_seen" or "step:<int>"
    new_position: tuple[float, float, float]
    new_yaw: float
    # computed by the generator: a look-alike lies within 1.0 m horizontally of the target's
    # old place (homeseek.episode_rules.distractor_near)
    distractor_near_old: bool


@dataclass
class HumanSpec:
    human_id: str
    waypoints: list[tuple[float, float]]
    speed: float


@dataclass
class Episode:
    episode_id: str
    scene_id: str
    split: str
    start: Pose2D
    query: str
    target: ObjectPlacement
    distractors: list[ObjectPlacement]
    move: MoveEvent | None
    humans: list[HumanSpec]
    seed: int


# Each parser takes a decoded JSON value and its dotted field name, used in error messages.


def _record(cls, value, name, **parsers):
    """Build dataclass `cls` from a JSON object that has exactly its fields."""
    if not isinstance(value, dict):
        raise EpisodeFormatError(f"{name or 'record'} must be an object")
    prefix = f"{name}." if name else ""
    expected = [f.name for f in fields(cls)]
    for key in expected:
        if key not in value:
            raise EpisodeFormatError(f"missing field '{prefix}{key}'")
    for key in value:
        if key not in expected:
            raise EpisodeFormatError(f"unknown field '{prefix}{key}'")
    return cls(**{key: parsers[key](value[key], prefix + key) for key in expected})


def _string(value, name):
    if not isinstance(value, str):
        raise EpisodeFormatError(f"{name} must be a string")
    return value


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise EpisodeFormatError(f"{name} must be an integer")
    return value


def _boolean(value, name):
    if not isinstance(value, bool):
        raise EpisodeFormatError(f"{name} must be true or false")
    return value


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EpisodeFormatError(f"{name} must be a finite number")
    return float(value)


def _array(value, name, parse):
    if not isinstance(value, list):
        raise EpisodeFormatError(f"{name} must be an array")
    return [parse(item, f"{name}[{i}]") for i, item in enumerate(value)]


def _vector(value, name, size):
    if not isinstance(value, list) or len(value) != size:
        raise EpisodeFormatError(f"{name} must be an array of {size} numbers")
    return tuple(_array(value, name, _number))


def _position(value, name):
    return _vector(value, name, 3)


def _waypoints(value, name):
    return _array(value, name, lambda v, n: _vector(v, n, 2))


def _split(value, name):
    if value not in SPLITS:
        raise EpisodeFormatError(f"{name} must be one of {', '.join(SPLITS)}, got {value!r}")
    return value


def _trigger(value, name):
    if not isinstance(value, str) or not _TRIGGER.fullmatch(value):
        raise EpisodeFormatError(
            f"{name} must be 'after_first_seen' or 'step:<int>', got {value!r}"
        )
    return value


def _pose(value, name):
    return _record(Pose2D, value, name, x=_number, y=_number, yaw=_number)


def _placement(value, name):
    return _record(
        ObjectPlacement,
        value,
        name,
        instance_id=_string,
        model_id=_string,
        category=_string,
        description=_string,
        position=_position,
        yaw=_number,
    )


def _move(value, name):
    if value is None:
        return None
    return _record(
        MoveEvent, value, name, trigger=_trigger, new_position=_position, new_yaw=_number,
        distractor_near_old=_boolean,
    )


def _human(value, name):
    return _record(HumanSpec, value, name, human_id=_string, waypoints=_waypoints, speed=_number)


def _episode(value):
    episode = _record(
        Episode,
        value,
        "",
        episode_id=_string,
        scene_id=_string,
        split=_split,
        start=_pose,
        query=_string,
        target=_placement,
        distractors=lambda v, n: _array(v, n, _placement),
        move=_move,
        humans=lambda v, n: _array(v, n, _human),
        seed=_integer,
    )
    target_id = episode.target.instance_id
    if any(d.instance_id == target_id for d in episode.distractors):
        raise EpisodeFormatError(f"distractor has the target's instance_id '{target_id}'")
    return episode


def load_episodes(path) -> list[Episode]:
    """Read episodes from a JSONL file, skipping blank lines."""
    episodes = []
    with Path(path).open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                episodes.append(_episode(json.loads(line)))
            except json.JSONDecodeError as error:
                raise EpisodeFormatError(f"line {line_no}: invalid JSON: {error.msg}") from error
            except EpisodeFormatError as error:
                raise EpisodeFormatError(f"line {line_no}: {error}") from error
    return episodes


def save_episodes(path, episodes) -> None:
    """Write episodes as JSONL, one per line."""
    with Path(path).open("w", encoding="utf-8") as file:
        file.writelines(json.dumps(asdict(e), allow_nan=False) + "\n" for e in episodes)
