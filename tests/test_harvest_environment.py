import json
from pathlib import Path

from harvesting.target_manager import (
    TargetManager
)

from harvesting.cut_interface import (
    CutInterfaceDetector
)

from harvesting.environment import (
    HarvestEnvironment
)


manager = TargetManager.from_environment()

detector = CutInterfaceDetector(manager)

environment = HarvestEnvironment(
    manager,detector
)

targets = sorted(manager.targets)

results = {
    "individual_tests":{},
    "cumulative_tests":{}
}


def print_report(report):

    keys = [
        "picked_targets",
        "active_cut",
        "original_obstacles",
        "updated_obstacles",
        "removed_tomatoes",
        "removed_unknown_points",
        "retained_unknown_points",
        "rod_capsules",
        "mixed_voxel_spheres",
        "fine_boxes",
        "coarse_boxes",
        "uncovered_points",
        "point_coverage_passed",
        "categories"
    ]

    for key in keys:

        print(
            key,":",report[key]
        )


print(
    "\n===== INDIVIDUAL ENVIRONMENT TEST ====="
)

for target in targets:

    db,report = environment.build(
        picked_targets=[target],
        active_cut=target
    )

    assert report["removed_tomatoes"]==1

    remaining = [
        item for item in db.items
        if item["category"]=="tomatoes"
    ]

    assert len(remaining)==len(targets)-1

    assert report["uncovered_points"]==0

    assert report["categories"].get(
        "cut_interface",0
    )>=1

    print("\nTarget:",target)

    print_report(report)

    results["individual_tests"][
        target
    ] = report


print(
    "\n===== CUMULATIVE ENVIRONMENT TEST ====="
)

picked = []

for target in targets:

    picked.append(target)

    db,report = environment.build(
        picked_targets=picked,
        active_cut=target
    )

    assert (
        report["removed_tomatoes"]
        ==len(picked)
    )

    remaining = [
        item for item in db.items
        if item["category"]=="tomatoes"
    ]

    assert (
        len(remaining)
        ==len(targets)-len(picked)
    )

    assert report["uncovered_points"]==0

    # Finish extraction: restore every
    # cut interface to normal obstacles.

    finished_db,finished_report = (
        environment.build(
            picked_targets=picked,
            active_cut=None
        )
    )

    assert finished_report[
        "categories"
    ].get("cut_interface",0)==0

    print("\nPicked:",picked)

    print_report(report)

    results["cumulative_tests"][
        target
    ] = {
        "active_extraction":report,
        "finished_extraction":
            finished_report
    }


results["all_tests_passed"] = True

results["nmpc_executed"] = False

results["physical_contact_validated"] = False

out = Path("results/general_harvest")

out.mkdir(
    parents=True,
    exist_ok=True
)

(
    out/"environment_test.json"
).write_text(
    json.dumps(results,indent=2)
)

print(
    "\n===== GENERAL ENVIRONMENT RESULT ====="
)

print(
    "Individual tests:",
    len(results["individual_tests"])
)

print(
    "Cumulative tests:",
    len(results["cumulative_tests"])
)

print("All tests passed: True")

print("Uncovered retained points: 0")
