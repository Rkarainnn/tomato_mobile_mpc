import json
from pathlib import Path

import symbolic_collision as sc

from harvesting.target_manager import TargetManager

from harvesting.cut_interface import (
    CutInterfaceDetector
)


manager = TargetManager.from_environment()

detector = CutInterfaceDetector(manager)

environment = sc.load_environment()

# Use the same scan source as the
# integrated environment model.

model_path = Path(environment["source"])

scan_dir = model_path.parent

raw_scans = [
    scan_dir/f"S{i}"/"scan.npz"
    for i in range(13)
]

for filename in raw_scans:

    assert filename.exists(), filename

print("\n===== GENERAL CUT INTERFACE TEST =====")

results = {}

for target in manager.targets.values():

    target_id = target.target_id

    result = detector.detect(
        target_id,
        raw_scans
    )

    results[target_id] = result

    print("\nTarget:",target_id)

    print("Status:",result["status"])

    if result["status"]!="INTERFACE_DETECTED":

        print(
            "Candidates:",
            result.get("branch_candidates",[])
        )

        continue

    print(
        "Fruit ID:",result["fruit_id"]
    )

    print(
        "Calyx ID:",result["calyx_id"]
    )

    print(
        "Stem ID:",result["stem_id"]
    )

    print(
        "Fixed branch ID:",
        result["fixed_branch_id"]
    )

    print(
        "Cut point:",
        result["cut_point_m"]
    )

    print(
        "Verified mixed voxels:",
        len(result["verified_mixed_voxels"])
    )

    print(
        "Unresolved mixed voxels:",
        len(result["unresolved_mixed_voxels"])
    )

    for row in result["verified_mixed_voxels"]:

        print(
            "  Index:",row["index"],
            "| IDs:",row["raw_ids"]
        )

passed = sum(
    result["status"]=="INTERFACE_DETECTED"
    for result in results.values()
)

summary = {
    "total_targets":len(results),
    "detected_interfaces":passed,
    "all_targets_passed":
        passed==len(results),
    "targets":results,
    "nmpc_executed":False,
    "physical_contact_validated":False
}

out = Path(
    "results/general_harvest"
)

out.mkdir(
    parents=True,exist_ok=True
)

(out/"cut_interfaces.json").write_text(
    json.dumps(summary,indent=2)
)

print("\n===== GENERAL CUT INTERFACE RESULT =====")

print("Total targets:",len(results))
print("Detected interfaces:",passed)
print("All targets passed:",summary["all_targets_passed"])
