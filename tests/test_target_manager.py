import json
from pathlib import Path

import numpy as np

from harvesting.target_manager import (
    TargetManager,
    TargetStatus
)

from harvesting.config import CONFIG


manager = TargetManager.from_environment()

print("\n===== AUTOMATIC TARGET DISCOVERY =====")

for target in manager.targets.values():

    print(
        target.target_id,
        "| Center:",
        np.round(target.center,6),
        "| Radius:",
        round(target.radius*1000,3),
        "mm",
        "| Status:",
        target.status.value
    )

print(
    "\nDetected targets:",
    len(manager.targets)
)

print("\n===== TARGET STATE TEST =====")

while manager.has_remaining_targets():

    target = manager.select_next_target()

    manager.activate(target.target_id)

    print(
        target.target_id,
        "-> ACTIVE"
    )

    manager.attach(target.target_id)

    print(
        target.target_id,
        "-> ATTACHED"
    )

    manager.complete(target.target_id)

    print(
        target.target_id,
        "-> COMPLETED"
    )

assert all(
    t.status==TargetStatus.COMPLETED
    for t in manager.targets.values()
)

print("\n===== TARGET MANAGER RESULT =====")

result = manager.summary()

result["state_machine_test_passed"] = True

result["robot_motion_executed"] = False
result["nmpc_executed"] = False

result["test_only"] = True

print(json.dumps(result,indent=2))

out = CONFIG.results_dir

out.mkdir(parents=True,exist_ok=True)

(out/"target_manager_test.json").write_text(
    json.dumps(result,indent=2)
)
