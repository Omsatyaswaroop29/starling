"""Tests for the phi-accrual failure detector. Pure Python, no transport,
no real clock - timestamps are synthetic. Run: python -m tests.test_phi_accrual"""
from starling.phi_accrual import PhiAccrualDetector


def _steady(detector, t0, interval, n):
    t = t0
    for _ in range(n):
        detector.heartbeat(t)
        t += interval
    return t


def test_phi_is_zero_immediately_after_a_heartbeat():
    d = PhiAccrualDetector(first_interval_estimate=0.4)
    t = _steady(d, 0.0, 0.4, 20)
    assert d.phi(t) < 1.0, "right after a heartbeat, silence is unremarkable"


def test_phi_climbs_with_silence_and_eventually_suspects():
    d = PhiAccrualDetector(threshold=8.5, min_std_deviation=0.2, first_interval_estimate=0.4)
    t = _steady(d, 0.0, 0.4, 20)
    assert not d.is_suspect(t + 0.4), "one missed beat shouldn't trip it"
    assert d.is_suspect(t + 5.0), "five seconds of silence after 0.4s beats must trip it"
    # phi rises monotonically with elapsed silence (below the float-underflow floor)
    assert d.phi(t + 1.2) > d.phi(t + 0.8) > d.phi(t + 0.4)


def test_jittery_unit_tolerates_proportionally_more_silence():
    steady = PhiAccrualDetector(threshold=8.5, min_std_deviation=0.05, first_interval_estimate=0.4)
    jittery = PhiAccrualDetector(threshold=8.5, min_std_deviation=0.05, first_interval_estimate=0.4)
    t = 0.0
    for i in range(30):
        steady.heartbeat(t)
        jittery.heartbeat(t + (0.15 if i % 2 == 0 else -0.1))  # noisy cadence
        t += 0.4
    silence = t + 1.5
    # same absolute silence should look more suspicious to the detector that has
    # only ever seen a metronomic cadence than to the one used to jitter
    assert steady.phi(silence) > jittery.phi(silence)


def test_unregistered_drone_has_zero_phi_until_first_heartbeat():
    d = PhiAccrualDetector()
    assert d.phi(100.0) == 0.0
    assert not d.is_suspect(100.0)


if __name__ == "__main__":
    import sys
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {e}")
        except Exception as e:  # noqa
            failed += 1
            print(f"  ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
