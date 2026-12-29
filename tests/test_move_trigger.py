from homeseek.move_trigger import MoveTrigger


def feed(trigger, px, n, in_view=False):
    return [trigger.update(px, in_view) for _ in range(n)]


def test_never_fires_before_the_target_was_seen():
    t = MoveTrigger()
    assert not any(feed(t, 0, 100))
    assert not any(feed(t, 39, 1) + feed(t, 0, 100))  # 39 px is not "seen"


def test_fires_on_the_twentieth_step_of_absence_and_only_once():
    t = MoveTrigger()
    feed(t, 40, 1)
    assert not any(feed(t, 0, 19))
    assert t.update(0, False)
    assert not any(feed(t, 0, 50) + feed(t, 500, 5) + feed(t, 0, 50))


def test_waits_while_the_new_place_is_in_view():
    t = MoveTrigger()
    feed(t, 100, 3)
    assert not any(feed(t, 0, 40, in_view=True))
    assert t.update(0, False)


def test_a_new_sighting_of_any_size_restarts_the_absence():
    t = MoveTrigger()
    feed(t, 100, 1)
    assert not any(feed(t, 0, 19) + feed(t, 1, 1) + feed(t, 0, 19))
    assert t.update(0, False)


def test_a_retracted_move_fires_again_while_the_conditions_hold():
    t = MoveTrigger()
    feed(t, 100, 1)
    assert feed(t, 0, 20)[-1]
    t.retract()
    assert not t.update(0, True)
    assert t.update(0, False)
    assert not t.update(0, False)
