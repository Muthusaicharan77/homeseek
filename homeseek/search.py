"""Search for one described object: explore, go to a remembered candidate, verify it up close."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from homeseek.episode import Pose2D
from homeseek.memory import Instance, SemanticMemory


@dataclass
class Frontier:
    position: np.ndarray  # world frame, x and y first
    value: float  # similarity of nearby observations to the query, in [0, 1]


@dataclass
class SearchConfig:
    match_threshold: float = 0.75  # memory similarity that makes an instance a candidate
    verify_threshold: float = 0.8  # close-up similarity that confirms the target
    verify_radius: float = 1.0  # for the caller: nothing seen this close means verify_score None
    w_value: float = 1.0
    w_dist: float = 0.2
    max_candidate_visits: int = 3


class State(Enum):
    EXPLORE = auto()
    GOTO_CANDIDATE = auto()
    VERIFY = auto()
    DONE = auto()
    FAILED = auto()


class Searcher:
    """State machine that decides where the robot goes next.

    Candidates in memory are preferred over frontiers. A candidate that looks wrong up close is a
    distractor and is never chosen again. A candidate that is not there is reported to memory as
    missing and is only chosen again once memory has a newer observation of it, at most
    `max_candidate_visits` times. DONE and FAILED are terminal.
    """

    def __init__(
        self,
        memory: SemanticMemory,
        query_emb: np.ndarray,
        category: str | None,
        cfg: SearchConfig,
    ) -> None:
        self.memory = memory
        self.query_emb = query_emb
        self.category = category
        self.cfg = cfg
        self.state = State.EXPLORE
        self.candidate_id: int | None = None
        self._goal: np.ndarray | None = None
        self._distractors: set[int] = set()
        self._missed_at: dict[int, float] = {}
        self._misses: dict[int, int] = {}

    def step(
        self,
        robot: Pose2D,
        frontiers: list[Frontier],
        at_goal: bool,
        verify_score: float | None,
        t: float,
    ) -> tuple[State, np.ndarray | None]:
        """Advance by one decision and return the state and the goal (world xy).

        `at_goal` refers to the goal returned by the previous call. `verify_score` is read only in
        VERIFY: the similarity of a close-up crop to the query, or None if nothing was seen.
        """
        if self.state in (State.DONE, State.FAILED):
            return self._result()

        if self.state is State.GOTO_CANDIDATE:
            if at_goal:
                self.state = State.VERIFY
            self._goal = _xy(self.memory.get(self.candidate_id).position)
            return self._result()

        if self.state is State.VERIFY:
            if verify_score is not None and verify_score >= self.cfg.verify_threshold:
                self.state = State.DONE
                return self._result()
            self._reject(verify_score, t)

        self._choose(robot, frontiers)
        return self._result()

    def _reject(self, verify_score: float | None, t: float) -> None:
        if verify_score is None:
            self.memory.report_missing(self.candidate_id, t)
            self._missed_at[self.candidate_id] = t
            self._misses[self.candidate_id] = self._misses.get(self.candidate_id, 0) + 1
        else:
            self._distractors.add(self.candidate_id)

    def _choose(self, robot: Pose2D, frontiers: list[Frontier]) -> None:
        candidate = self._best_candidate()
        self.candidate_id = None if candidate is None else candidate.instance_id
        if candidate is not None:
            self.state = State.GOTO_CANDIDATE
            self._goal = _xy(candidate.position)
        elif frontiers:

            def score(frontier: Frontier) -> float:
                distance = np.linalg.norm(_xy(frontier.position) - (robot.x, robot.y))
                return self.cfg.w_value * frontier.value - self.cfg.w_dist * float(distance)

            self.state = State.EXPLORE
            self._goal = _xy(max(frontiers, key=score).position)
        else:
            self.state = State.FAILED
            self._goal = None

    def _best_candidate(self) -> Instance | None:
        for instance_id, similarity in self.memory.rank(self.query_emb, self.category):
            if similarity < self.cfg.match_threshold:
                break
            if instance_id in self._distractors:
                continue
            if self._misses.get(instance_id, 0) >= self.cfg.max_candidate_visits:
                continue
            instance = self.memory.get(instance_id)
            if instance.last_seen > self._missed_at.get(instance_id, -np.inf):
                return instance
        return None

    def _result(self) -> tuple[State, np.ndarray | None]:
        return self.state, None if self._goal is None else self._goal.copy()


def _xy(position: np.ndarray) -> np.ndarray:
    return np.array(position[:2], dtype=float)
