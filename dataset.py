from benders.gnc import *
from benders.runner import fly_mission

DURATION = 240.0
RUNS = {
    "wind_eq16": {
        "mission": Mission(
            [
                Segment(
                    corners=[
                        (0.0, 0.0, 100.0),
                        (300.0, 0.0, 100.0),
                        (300.0, 300.0, 100.0),
                    ],
                    wind_source="zero",
                    name="A",
                ),
                Segment(
                    corners=[
                        (300.0, 300.0, 100.0),
                        (0.0, 300.0, 100.0),
                        (0.0, 600.0, 100.0),
                    ],
                    wind_source="fixed",
                    wind=(-5.0, 0.0, 0.0),
                    name="B",
                ),
            ]
        ),
        "wind": (-5.0, 0.0, 0.0),
        "crab_compensation": True,
    },
    "wind_eq17": {
        "mission": Mission(
            [
                Segment(
                    corners=[
                        (0.0, 0.0, 100.0),
                        (300.0, 0.0, 100.0),
                        (300.0, 300.0, 100.0),
                    ],
                    wind_source="zero",
                    name="A",
                ),
                Segment(
                    corners=[
                        (300.0, 300.0, 100.0),
                        (0.0, 300.0, 100.0),
                        (0.0, 600.0, 100.0),
                    ],
                    wind_source="fixed",
                    wind=(-5.0, 0.0, 0.0),
                    name="B",
                ),
            ]
        ),
        "wind": (-5.0, 0.0, 0.0),
        "crab_compensation": False,
    },
    "calm_eq16": {
        "mission": Mission(
            [
                Segment(
                    corners=[
                        (0.0, 0.0, 100.0),
                        (300.0, 0.0, 100.0),
                        (300.0, 300.0, 100.0),
                    ],
                    wind_source="zero",
                    name="A",
                ),
                Segment(
                    corners=[
                        (300.0, 300.0, 100.0),
                        (0.0, 300.0, 100.0),
                        (0.0, 600.0, 100.0),
                    ],
                    wind_source="fixed",
                    wind=(-5.0, 0.0, 0.0),
                    name="B",
                ),
            ]
        ),
        "wind": (0.0, 0.0, 0.0),
        "crab_compensation": True,
    },
}


def main():
    logs, gncs = {}, {}
    for name, kw in RUNS.items():
        # note: fly_mission wind = real wind, Mission Segment wind = estimated wind
        logs[name], gncs[name] = fly_mission(duration=DURATION, estimator=None, **kw)
        print(f"[dataset] Completed Mission {name}")
    print(logs)


if __name__ == "__main__":
    main()
