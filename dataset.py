from runner import fly_mission
from benders.gnc import *

DURATION = 240.0
RUNS = {
    "wind_eq16": {
        "mission": Mission(
            [
                Segment(corners=CORNERS_A, wind_source="zero", name="A"),
                Segment(
                    corners=CORNERS_B,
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
                Segment(corners=CORNERS_A, wind_source="zero", name="A"),
                Segment(
                    corners=CORNERS_B,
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
                Segment(corners=CORNERS_A, wind_source="zero", name="A"),
                Segment(
                    corners=CORNERS_B,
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
    print(logs)


if __name__ == "__main__":
    main()
