"""Search for one described object: explore, go to a remembered candidate, verify it up close.

Positions are in the world frame (see `homeseek.geometry`). The thresholds in `SearchConfig`
are placeholders for embeddings of the same kind; plan 4 calibrates them (text-to-image cosines
are much lower).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from homeseek.episode import Pose2D
from homeseek.memory import Instance, MemoryView


@dataclass
class Frontier:
    position: np.ndarray  # world frame, x and y first
    value: float  # similarity of nearby observations to the query, in [0, 1]


@dataclass
class SearchConfig:
    match_threshold: float = 0.75  # memory similarity that makes an instance a candidate
    verify_threshold: float = 0.8  # close-up similarity that confirms the target
    verify_radius: float = 1.0  # for the caller: how close a view counts as a close-up, metres
    w_value: float = 1.0
    w_dist: float = 0.2
    max_candidate_visits: int = 3  # misses plus failed approaches per instance
    max_verify_steps: int = 5  # pending verdicts in VERIFY before it counts as not seen
    frontier_tolerance: float = 0.25  # metres: a failed frontier blocks this radius around it


class State(Enum):
    EXPLORE = auto()
    GOTO_CANDIDATE = auto()
    VERIFY = auto()
    DONE = auto()
    FAILED = auto()


class Sighting(Enum):
    """What the close-up view associated with the candidate's own instance."""

    SEEN = auto()  # a detection that memory associated with the candidate's instance
    NOT_SEEN = auto()  # the candidate's place was in view; nothing associated with it
    PENDING = auto()  # not ready to judge yet (e.g. the view is still turning towards it)


@dataclass(frozen=True)
class Verdict:
    """The close-up verdict on the candidate's instance.

    `score` is given with SEEN only: the similarity to the query of the detection associated
    with the candidate's instance. At or above `verify_threshold` it is the target; below, the
    instance is a distractor. A detection that memory associated with a different instance is
    not a verdict on the candidate: if nothing else was associated with it, report NOT_SEEN.
    """

    sighting: Sighting
    score: float | None = None

    def __post_init__(self) -> None:
        if self.sighting is Sighting.SEEN:
            if self.score is None or not math.isfinite(self.score):
                raise ValueError(f"a SEEN verdict needs a finite score, got {self.score}")
        elif self.score is not None:
            raise ValueError(f"only a SEEN verdict has a score, got {self.sighting.name}")


class Searcher:
    """State machine that decides where the robot goes next.

    Candidates in memory are preferred over frontiers. Correction state lives in memory, so a
    second searcher on the same memory makes the same choices: a candidate seen up close but not
    the target is reported as a distractor and never chosen again; a candidate not there is
    reported missing and only chosen again once memory has a newer observation of it. A goal
    the robot cannot reach (`goal_failed`) is not evidence about the object: a candidate counts
    a visit and is skipped until seen again, a frontier is blacklisted for the rest of the
    search. A candidate is chosen at most `max_candidate_visits` times (misses plus failed
    approaches). DONE and FAILED are terminal.
    """

    def __init__(
        self,
        memory: MemoryView,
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
        self._visits: dict[int, int] = {}
        self._unreachable_at: dict[int, float] = {}
        self._blacklist: list[np.ndarray] = []
        self._pending = 0

    def step(
        self,
        robot: Pose2D,
        frontiers: list[Frontier],
        at_goal: bool,
        verdict: Verdict | None,
        t: float,
        goal_failed: bool = False,
    ) -> tuple[State, np.ndarray | None]:
        """Advance by one decision and return the state and the goal (world xy).

        `at_goal` and `goal_failed` refer to the goal returned by the previous call;
        `goal_failed` (the local planner gave up on it) wins over `at_goal` and is ignored in
        VERIFY. `verdict` is read only in VERIFY, where None counts as PENDING.

        Do not call it before the first map exists: with an empty memory and no frontiers the
        search is FAILED, and FAILED is terminal.
        """
        if verdict is not None and not isinstance(verdict, Verdict):
            raise TypeError(f"verdict must be a Verdict or None, got {type(verdict).__name__}")
        if self.state in (State.DONE, State.FAILED):
            return self._result()

        if self.state is State.GOTO_CANDIDATE:
            if goal_failed:
                self._count_visit(self.candidate_id)
                self._unreachable_at[self.candidate_id] = t
            else:
                if at_goal:
                    self.state = State.VERIFY
                    self._pending = 0
                self._goal = _xy(self.memory.get(self.candidate_id).position)
                return self._result()

        elif self.state is State.VERIFY:
            if verdict is None or verdict.sighting is Sighting.PENDING:
                self._pending += 1
                if self._pending < self.cfg.max_verify_steps:
                    return self._result()
                verdict = Verdict(Sighting.NOT_SEEN)
            if verdict.sighting is Sighting.SEEN and verdict.score >= self.cfg.verify_threshold:
                self.state = State.DONE
                return self._result()
            if verdict.sighting is Sighting.SEEN:
                self.memory.report_distractor(self.candidate_id, t)
            else:
                self.memory.report_missing(self.candidate_id, t)
                self._count_visit(self.candidate_id)

        elif goal_failed and self._goal is not None:  # EXPLORE: the frontier cannot be reached
            self._blacklist.append(self._goal.copy())

        self._choose(robot, frontiers)
        return self._result()

    def _count_visit(self, instance_id: int) -> None:
        self._visits[instance_id] = self._visits.get(instance_id, 0) + 1

    def _blocked(self, frontier: Frontier) -> bool:
        xy = _xy(frontier.position)
        return any(np.linalg.norm(xy - b) <= self.cfg.frontier_tolerance for b in self._blacklist)

    def _choose(self, robot: Pose2D, frontiers: list[Frontier]) -> None:
        candidate = self._best_candidate()
        self.candidate_id = None if candidate is None else candidate.instance_id
        open_frontiers = [f for f in frontiers if not self._blocked(f)]
        if candidate is not None:
            self.state = State.GOTO_CANDIDATE
            self._goal = _xy(candidate.position)
        elif open_frontiers:

            def score(frontier: Frontier) -> float:
                distance = np.linalg.norm(_xy(frontier.position) - (robot.x, robot.y))
                return self.cfg.w_value * frontier.value - self.cfg.w_dist * float(distance)

            self.state = State.EXPLORE
            self._goal = _xy(max(open_frontiers, key=score).position)
        else:
            self.state = State.FAILED
            self._goal = None

    def _best_candidate(self) -> Instance | None:
        ranked = self.memory.rank(
            self.query_emb, self.category, exclude_missed=True, exclude_distractors=True
        )
        for instance_id, similarity in ranked:
            if similarity < self.cfg.match_threshold:
                break
            if self._visits.get(instance_id, 0) >= self.cfg.max_candidate_visits:
                continue
            instance = self.memory.get(instance_id)
            if instance.last_seen > self._unreachable_at.get(instance_id, -np.inf):
                return instance
        return None

    def _result(self) -> tuple[State, np.ndarray | None]:
        return self.state, None if self._goal is None else self._goal.copy()


def _xy(position: np.ndarray) -> np.ndarray:
    return np.array(position[:2], dtype=float)
