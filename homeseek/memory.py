"""Semantic memory of object instances, with correction when an object has been moved.

Positions are in the world frame (see `homeseek.geometry`). Memory holds the correction state
too: when an instance was last missed, whether it was judged a distractor, and an append-only
log of those corrections. A memory serves one episode, so one query: "distractor" means "not the
target of this episode".

The thresholds in `MemoryConfig` (and in `homeseek.search.SearchConfig`) are placeholders for
embeddings of the same kind (image to image). Plan 4 calibrates them; text-to-image cosines are
much lower.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np


@dataclass
class Detection:
    category: str
    position: np.ndarray  # world frame, shape (3,)
    embedding: np.ndarray  # L2-normalised by the caller; zero or non-finite raises ValueError
    score: float
    t: float


@dataclass
class Instance:
    instance_id: int
    category: str
    position: np.ndarray  # mean over all observations
    embedding: np.ndarray  # mean over all observations, L2-normalised
    n_obs: int
    last_seen: float
    confidence: float
    stale: bool
    last_missed: float | None = None  # time of the last report_missing
    distractor: bool = False  # seen up close and judged not the target


@dataclass(frozen=True)
class Correction:
    """One entry of the correction log. kind: "missed", "stale" or "distractor"."""

    instance_id: int
    t: float
    kind: str


@dataclass
class MemoryConfig:
    assoc_dist: float = 0.5  # metres
    assoc_sim: float = 0.8  # placeholder, see the module docstring
    miss_decay: float = 0.5
    stale_below: float = 0.2


class MemoryView(Protocol):
    """What the searcher needs from memory, so a service proxy can stand in for it (plan 3)."""

    def rank(
        self,
        query_emb: np.ndarray,
        category: str | None = None,
        exclude_missed: bool = False,
        exclude_distractors: bool = False,
    ) -> list[tuple[int, float]]: ...

    def get(self, instance_id: int) -> Instance: ...

    def report_missing(self, instance_id: int, t: float) -> None: ...

    def report_distractor(self, instance_id: int, t: float) -> None: ...

    def corrections(self) -> list[Correction]: ...


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if not np.isfinite(v).all() or norm == 0:
        raise ValueError(f"embedding must be finite and non-zero, got {v}")
    return v / norm


def _copy(inst: Instance) -> Instance:
    return replace(inst, position=inst.position.copy(), embedding=inst.embedding.copy())


class SemanticMemory:
    """Stores every object instance seen. Returned instances are copies."""

    def __init__(self, cfg: MemoryConfig) -> None:
        self.cfg = cfg
        self._instances: dict[int, Instance] = {}
        self._embedding_sums: dict[int, np.ndarray] = {}
        self._log: list[Correction] = []

    def add(self, det: Detection) -> int:
        """Merge the detection into the closest matching instance, or start a new one.

        Raises ValueError for a zero or non-finite embedding, before any state changes.
        """
        position = np.array(det.position, dtype=float)
        embedding = np.array(det.embedding, dtype=float)
        unit = _unit(embedding)
        inst = self._match(det.category, position, unit)

        if inst is None:
            new_id = len(self._instances)
            self._instances[new_id] = Instance(
                new_id, det.category, position, unit, 1, det.t, 1.0, False
            )
            self._embedding_sums[new_id] = embedding
            return new_id

        inst.n_obs += 1
        inst.position += (position - inst.position) / inst.n_obs
        self._embedding_sums[inst.instance_id] += embedding
        inst.embedding = _unit(self._embedding_sums[inst.instance_id])
        inst.last_seen = det.t
        inst.confidence = 1.0
        return inst.instance_id

    def _match(self, category: str, position: np.ndarray, query: np.ndarray) -> Instance | None:
        best, best_dist = None, np.inf
        for inst in self._instances.values():
            if inst.stale or inst.category != category:
                continue
            dist = np.linalg.norm(inst.position - position)
            close = dist <= self.cfg.assoc_dist and dist < best_dist
            if close and inst.embedding @ query >= self.cfg.assoc_sim:
                best, best_dist = inst, dist
        return best

    def instances(self) -> list[Instance]:
        """All instances in order of id, stale ones included."""
        return [_copy(inst) for inst in self._instances.values()]

    def get(self, instance_id: int) -> Instance:
        return _copy(self._instances[instance_id])

    def rank(
        self,
        query_emb: np.ndarray,
        category: str | None = None,
        exclude_missed: bool = False,
        exclude_distractors: bool = False,
    ) -> list[tuple[int, float]]:
        """(id, cosine similarity) of every instance that is not stale, best first.

        With exclude_missed, instances missed since they were last seen (last_missed >=
        last_seen) are left out; with exclude_distractors, instances judged distractors are.
        Equal similarities (to 1e-9) are ordered by confidence, then by last sighting, so an
        object seen again elsewhere comes before the place where it was missed. Raises
        ValueError for a zero or non-finite query.
        """
        query = _unit(np.asarray(query_emb, dtype=float))

        def wanted(inst: Instance) -> bool:
            if inst.stale or (category is not None and inst.category != category):
                return False
            if exclude_distractors and inst.distractor:
                return False
            missed = inst.last_missed is not None and inst.last_missed >= inst.last_seen
            return not (exclude_missed and missed)

        scored = [
            (inst.instance_id, float(inst.embedding @ query))
            for inst in self._instances.values()
            if wanted(inst)
        ]

        def order(pair: tuple[int, float]) -> tuple[float, float, float]:
            inst = self._instances[pair[0]]
            return round(pair[1], 9), inst.confidence, inst.last_seen

        return sorted(scored, key=order, reverse=True)

    def report_missing(self, instance_id: int, t: float) -> None:
        """The instance was expected but not there at time t: lower the confidence in it."""
        inst = self._instances[instance_id]
        inst.confidence *= self.cfg.miss_decay
        inst.last_missed = t
        self._log.append(Correction(instance_id, t, "missed"))
        if not inst.stale and inst.confidence < self.cfg.stale_below:
            inst.stale = True
            self._log.append(Correction(instance_id, t, "stale"))

    def report_distractor(self, instance_id: int, t: float) -> None:
        """The instance was seen up close at time t and is not the target. Confidence in the
        instance itself is unchanged; the flag stays for the rest of the episode."""
        self._instances[instance_id].distractor = True
        self._log.append(Correction(instance_id, t, "distractor"))

    def corrections(self) -> list[Correction]:
        """A copy of the correction log, oldest first."""
        return list(self._log)
