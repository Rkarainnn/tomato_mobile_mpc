import json
from pathlib import Path

import numpy as np
import casadi as ca

DT = 0.1
VMAX = 0.35
AMAX = 0.70

INPUT = Path("results/rrt_smoothed/T2")
OUTPUT = Path("results/rrt_reference/T2")

MODES = [
    "RIGID",
    "SOFT_CLEARANCE",
    "RIGID_SOFT"
]

tcp = ca.Function.load(
    "results/tool_kinematics_v2/tcp_position.casadi"
)

direction = ca.Function.load(
    "results/tool_kinematics_v2/tcp_direction.casadi"
)

source = json.loads(
    (INPUT/"comparison.json").read_text()
)

for mode in MODES:

    result = source["modes"][mode]

    assert result["status"] == "PASS"

    with np.load(INPUT/(mode+"_path.npz")) as data:
        path = data["q_rad"].copy()
        target = data["target_m"].copy()

    Q = [path[0].copy()]
    V = [np.zeros(6)]
    A = [np.zeros(6)]

    for qa, qb in zip(path[:-1], path[1:]):

        delta = qb-qa
        distance = np.max(np.abs(delta))

        duration = max(
            DT,
            1.875*distance/VMAX,
            np.sqrt(5.773503*distance/AMAX)
        )

        n = int(np.ceil(duration/DT))
        duration = n*DT

        for i in range(1,n+1):

            t = i/n

            s = 10*t**3-15*t**4+6*t**5

            ds = (
                30*t**2-60*t**3+30*t**4
            )/duration

            dds = (
                60*t-180*t**2+120*t**3
            )/duration**2

            Q.append(qa+delta*s)
            V.append(delta*ds)
            A.append(delta*dds)

    Q = np.asarray(Q)
    V = np.asarray(V)
    A = np.asarray(A)

    U = np.diff(Q,axis=0)/DT

    T = np.arange(len(Q))*DT

    P = np.array([
        np.asarray(tcp(q)).reshape(3)
        for q in Q
    ])

    D = np.array([
        np.asarray(direction(q)).reshape(3)
        for q in Q
    ])

    goal_direction = np.asarray(
        result["goal"]["direction"]
    )

    angle = np.degrees(np.arccos(
        np.clip(
            np.dot(D[-1],goal_direction),
            -1,1
        )
    ))

    vmax = float(np.max(np.abs(V)))
    amax = float(np.max(np.abs(A)))

    assert vmax <= VMAX+1e-8
    assert amax <= AMAX+1e-8
    assert np.max(np.abs(U)) <= VMAX+1e-8

    out = OUTPUT/mode
    out.mkdir(parents=True,exist_ok=True)

    np.savez_compressed(
        out/"rigid_trajectory.npz",
        q_rad=Q,
        u_rad_s=U,
        q_dot_rad_s=V,
        q_ddot_rad_s2=A,
        position_m=P,
        direction=D,
        target_m=target,
        time_s=T
    )

    summary = {
        "status": "REFERENCE_READY",
        "target_id": "T2",
        "mode": mode,
        "controller": "Quintic reference trajectory",
        "executed_steps": len(U),
        "simulated_duration_s": float(T[-1]),
        "final_error_mm": float(
            np.linalg.norm(P[-1]-target)*1000
        ),
        "final_direction_error_deg": float(angle),
        "final_target_clearance_mm":
            result["goal"]["fruit_gap_mm"],
        "max_velocity_rad_s": vmax,
        "max_acceleration_rad_s2": amax,
        "tcp_path_length_m": float(
            np.linalg.norm(
                np.diff(P,axis=0),axis=1
            ).sum()
        ),
        "source_path_metrics": result["after"],
        "nmpc_executed": False,
        "physical_contact_validated": False
    }

    (out/"rigid_summary.json").write_text(
        json.dumps(summary,indent=2)
    )

    print("\n=====",mode,"=====")

    for k,v in summary.items():
        print(k,":",v)

    print("Saved:",out)

print("\nREFERENCE TRAJECTORIES READY")
