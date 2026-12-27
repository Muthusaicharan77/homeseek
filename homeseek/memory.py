"""Semantic memory of object instances, with correction when an object has been moved."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass
class Detection:
    category: str
    position: np.ndarray  # world frame, shape (3,)
    embedding: np.ndarray  # L2-normalised by the caller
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


@dataclass
class MemoryConfig:
    assoc_dist: float = 0.5
    assoc_sim: float = 0.8
    miss_decay: float = 0.5
    stale_below: float = 0.2


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _copy(inst: Instance) -> Instance:
    return replace(inst, position=inst.position.copy(), embedding=inst.embedding.copy())


class SemanticMemory:
    """Stores every object instance seen. Returned instances are copies."""

    def __init__(self, cfg: MemoryConfig) -> None:
        self.cfg = cfg
        self._instances: dict[int, Instance] = {}
        self._embedding_sums: dict[int, np.ndarray] = {}

    def add(self, det: Detection) -> int:
        """Merge the detection into the closest matching instance, or start a new one."""
        position = np.array(det.position, dtype=float)
        embedding = np.array(det.embedding, dtype=float)
        inst = self._match(det.category, position, embedding)

        if inst is None:
            new_id = len(self._instances)
            self._instances[new_id] = Instance(
                new_id, det.category, position, _unit(embedding), 1, det.t, 1.0, False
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

    def _match(self, category: str, position: np.ndarray, embedding: np.ndarray) -> Instance | None:
        query = _unit(embedding)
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

    def rank(self, query_emb: np.ndarray, category: str | None = None) -> list[tuple[int, float]]:
        """(id, cosine similarity) of every instance that is not stale, best first.

        Equal similarities (to 1e-9) are ordered by confidence, then by last sighting, so an
        object seen again elsewhere comes before the place where it was missed.
        """
        query = _unit(np.asarray(query_emb, dtype=float))
        scored = [
            (inst.instance_id, float(inst.embedding @ query))
            for inst in self._instances.values()
            if not inst.stale and (category is None or inst.category == category)
        ]

        def order(pair: tuple[int, float]) -> tuple[float, float, float]:
            inst = self._instances[pair[0]]
            return round(pair[1], 9), inst.confidence, inst.last_seen

        return sorted(scored, key=order, reverse=True)

    def report_missing(self, instance_id: int, t: float) -> None:
        """The instance was expected but not there at time t: lower the confidence in it."""
        inst = self._instances[instance_id]
        inst.confidence *= self.cfg.miss_decay
        inst.stale = inst.confidence < self.cfg.stale_below
