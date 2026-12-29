"""When a moved target changes place: after it has been seen, once it is out of sight."""

from __future__ import annotations

from homeseek.sim.visibility import MIN_PX

GONE_STEPS = 20  # 2 s of sim time


class MoveTrigger:
    """``update`` once per frame. The target is first seen with ``min_px`` pixels. After that
    it returns True once: on the first frame where the target has had no pixel at all for
    ``gone_steps`` frames in a row and the new place is not in view."""

    def __init__(self, min_px: int = MIN_PX, gone_steps: int = GONE_STEPS):
        self.min_px, self.gone_steps = min_px, gone_steps
        self.first_seen = False
        self.fired = False
        self._gone = 0

    def update(self, target_px: int, new_place_in_view: bool) -> bool:
        if not self.first_seen:
            self.first_seen = target_px >= self.min_px
            return False
        self._gone = 0 if target_px > 0 else self._gone + 1
        if self.fired or new_place_in_view or self._gone < self.gone_steps:
            return False
        self.fired = True
        return True

    def retract(self) -> None:
        """The move could not be made after all: fire again on a later frame that allows it."""
        self.fired = False
