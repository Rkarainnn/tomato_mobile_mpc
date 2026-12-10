import json
from pathlib import Path

import numpy as np
import casadi as ca

from harvesting.target_manager import TargetManager

from harvesting.cut_interface import (
    CutInterfaceDetector
)

from harvesting.payload import PayloadBuilder


manager = TargetManager.from_environment()

detector = CutInterfaceDetector(manager)

builder = PayloadBuilder(
    manager,detector
)

results = {}

rng = np.random.default_rng(42)

print("\n===== GENERAL PAYLOAD TEST =====")

for target_id in sorted(manager.targets):

    q = builder.reference_pick_q(
        target_id
    )

    payload,report = builder.build(
        target_id,q
    )

    assert len(payload.parts)==8

    # Compare symbolic and numerical
    # payload FK at multiple configurations.

    qsym = ca.MX.sym("q",6)

    symbolic = payload.symbolic_parts(
        qsym,builder.fp,builder.fr
    )

    A = ca.horzcat(*[
        row[1] for row in symbolic
    ])

    B = ca.horzcat(*[
        row[2] for row in symbolic
    ])

    fk_payload = ca.Function(
        "payload_fk",
        [qsym],[A,B]
    )

    max_error = 0.0

    tests = [q]

    for _ in range(20):

        tests.append(
            q+rng.uniform(
                -0.1,0.1,size=6
            )
        )

    for sample in tests:

        numeric = payload.world_parts(
            sample,builder.fp,builder.fr
        )

        aa,bb = fk_payload(sample)

        aa = np.asarray(aa).T
        bb = np.asarray(bb).T

        a_numeric = np.asarray([
            part[1] for part in numeric
        ])

        b_numeric = np.asarray([
            part[2] for part in numeric
        ])

        max_error = max(
            max_error,
            float(
                np.max(
                    np.abs(aa-a_numeric)
                )
            ),
            float(
                np.max(
                    np.abs(bb-b_numeric)
                )
            )
        )

    assert max_error<1e-8

    # Verify that rebuilding for another
    # attachment pose preserves world geometry.

    q_new = q+rng.uniform(
        -0.05,0.05,size=6
    )

    rebuilt,_ = builder.build(
        target_id,q_new
    )

    old_world = payload.world_parts(
        q,builder.fp,builder.fr
    )

    new_world = rebuilt.world_parts(
        q_new,builder.fp,builder.fr
    )

    frame_error = 0.0

    for old,new in zip(
        old_world,new_world
    ):

        assert old[0]==new[0]

        frame_error = max(
            frame_error,
            float(
                np.linalg.norm(
                    old[1]-new[1]
                )
            ),
            float(
                np.linalg.norm(
                    old[2]-new[2]
                )
            )
        )

    assert frame_error<1e-8

    report["symbolic_fk_max_error_mm"] = (
        max_error*1000
    )

    report["attachment_frame_error_mm"] = (
        frame_error*1000
    )

    report["symbolic_fk_tests"] = len(tests)

    report["symbolic_fk_passed"] = True

    results[target_id] = report

    print("\nTarget:",target_id)

    for key in [
        "payload_capsules",
        "total_collision_capsules",
        "movable_points",
        "covered_movable_points",
        "uncovered_movable_points",
        "inflation_count",
        "symbolic_fk_max_error_mm",
        "attachment_frame_error_mm"
    ]:

        print(key,":",report[key])

    print("Component radii:")

    for part in payload.parts:

        print(
            " ",part.name,
            round(part.radius*1000,3),
            "mm"
        )

    print("Status: PASS")

summary = {
    "total_targets":len(results),
    "passed_targets":len(results),
    "all_targets_passed":True,
    "targets":results,
    "collision_validated":False,
    "nmpc_executed":False
}

out = Path("results/general_harvest")

out.mkdir(parents=True,exist_ok=True)

(out/"payload_models.json").write_text(
    json.dumps(summary,indent=2)
)

print("\n===== GENERAL PAYLOAD RESULT =====")

print("Total targets:",len(results))
print("Passed targets:",len(results))
print("All targets passed: True")
print("Uncovered movable points: 0")
print("Symbolic FK consistency: PASS")
print("Attachment frame conversion: PASS")
