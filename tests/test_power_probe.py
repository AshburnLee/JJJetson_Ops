"""INA3221 VDD_IN 功率探针。没有该 hwmon 时 skip。"""

from __future__ import annotations

import power_probe_me


def test_power_probe_query_mw() -> None:
    try:
        mw = power_probe_me.query_mw()
    except RuntimeError as exc:
        print(f"Passed test_power_probe_query_mw skipped ({exc})")
        return
    assert mw > 0.0
    print(f"Passed test_power_probe_query_mw mw={mw:.1f} w={mw / 1000.0:.2f}")


if __name__ == "__main__":
    test_power_probe_query_mw()
