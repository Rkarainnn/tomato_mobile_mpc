import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()

parser.add_argument(
    "--root",
    type=Path,
    default=None
)

args = parser.parse_args()

if args.root is None:

    roots = [
        p.parent
        for p in Path("results").rglob(
            "mission_rgbd/summary.json"
        )
        if (p.parent/"return_home.npz").exists()
    ]

    if not roots:
        raise RuntimeError(
            "No completed mission found"
        )

    MISSION = max(
        roots,
        key=lambda p:(
            p/"summary.json"
        ).stat().st_mtime
    )

else:

    MISSION = args.root

OUT = MISSION.parent/"mission_nmpc_reference"
OUT.mkdir(parents=True,exist_ok=True)

DT = 0.1
VMAX = 0.35
AMAX = 0.70

summary = json.loads(
    (MISSION/"summary.json").read_text()
)

assert summary
assert all(
    row["status"]=="MISSION_PATH_CANDIDATE"
    for row in summary
)

def parameterize(path):

    path = np.asarray(path,float)

    assert path.ndim==2
    assert path.shape[1]==6
    assert np.isfinite(path).all()

    positions = [path[0]]
    velocities = [np.zeros(6)]
    accelerations = [np.zeros(6)]

    for a,b in zip(path[:-1],path[1:]):

        delta = b-a
        distance = np.abs(delta).max()

        if distance<1e-10:
            continue

        duration = max(
            DT,
            1.875*distance/VMAX,
            np.sqrt(
                5.773503*distance/AMAX
            )
        )

        n = int(np.ceil(duration/DT))
        duration = n*DT

        for tau in np.linspace(
            0,1,n+1
        )[1:]:

            s = (
                10*tau**3
                -15*tau**4
                +6*tau**5
            )

            ds = (
                30*tau**2
                -60*tau**3
                +30*tau**4
            )/duration

            dds = (
                60*tau
                -180*tau**2
                +120*tau**3
            )/duration**2

            positions.append(a+s*delta)
            velocities.append(ds*delta)
            accelerations.append(dds*delta)

    q = np.asarray(positions)
    dq = np.asarray(velocities)
    ddq = np.asarray(accelerations)

    assert np.max(np.abs(dq))<=VMAX+1e-8
    assert np.max(np.abs(ddq))<=AMAX+1e-8

    return q,dq,ddq


all_q = []
all_dq = []
all_ddq = []

events = []
report = []

previous = None
sample_index = 0

def add_phase(target,phase,path):

    global previous,sample_index

    q,dq,ddq = parameterize(path)

    if previous is not None:

        if not np.allclose(
            previous,q[0],atol=1e-7
        ):
            raise RuntimeError(
                f"Discontinuous path: "
                f"{target} {phase}"
            )

    duration = (len(q)-1)*DT

    row = {
        "target":target,
        "phase":phase,
        "start_sample":sample_index,
        "end_sample":sample_index+len(q)-1,
        "duration_s":duration,
        "max_velocity_rad_s":
            float(np.abs(dq).max()),
        "max_acceleration_rad_s2":
            float(np.abs(ddq).max())
    }

    report.append(row)

    np.savez_compressed(
        OUT/f"{target}_{phase}.npz",
        q_rad=q,
        dq_rad_s=dq,
        ddq_rad_s2=ddq,
        time_s=np.arange(len(q))*DT
    )

    if previous is None:

        all_q.extend(q)
        all_dq.extend(dq)
        all_ddq.extend(ddq)

    else:

        all_q.extend(q[1:])
        all_dq.extend(dq[1:])
        all_ddq.extend(ddq[1:])

    sample_index += len(q)-1
    previous = q[-1].copy()

    print(
        target,
        phase,
        "| samples:",len(q),
        "| duration:",round(duration,2),
        "| vmax:",round(
            np.abs(dq).max(),4
        ),
        "| amax:",round(
            np.abs(ddq).max(),4
        )
    )


print("===== NMPC REFERENCE PREPARATION =====")
print("Mission:",MISSION)

for row in summary:

    tid = row["target"]

    with np.load(
        MISSION/f"{tid}_mission.npz"
    ) as data:

        approach = data["approach_q_rad"]
        extraction = data["extraction_q_rad"]
        transport = data["transport_q_rad"]
        drop = float(data["release_drop_m"])

    add_phase(tid,"APPROACH",approach)

    events.append({
        "sample":sample_index,
        "target":tid,
        "event":"GRASP_REQUEST",
        "cut_alpha":row.get("cut_alpha",1.0)
    })

    add_phase(tid,"EXTRACTION",extraction)
    add_phase(tid,"TRANSPORT",transport)

    events.append({
        "sample":sample_index,
        "target":tid,
        "event":"RELEASE_REQUEST",
        "planned_drop_m":drop
    })

    # Reference hold only.
    # Actual release must be validated
    # during simulation execution.

    hold = np.repeat(
        previous[None,:],
        11,
        axis=0
    )

    add_phase(tid,"RELEASE_HOLD",hold)

with np.load(
    MISSION/"return_home.npz"
) as data:

    add_phase(
        "MISSION",
        "RETURN_HOME",
        data["q_rad"]
    )

q = np.asarray(all_q)
dq = np.asarray(all_dq)
ddq = np.asarray(all_ddq)

np.savez_compressed(
    OUT/"continuous_reference.npz",
    q_rad=q,
    dq_rad_s=dq,
    ddq_rad_s2=ddq,
    time_s=np.arange(len(q))*DT
)

(OUT/"events.json").write_text(
    json.dumps(events,indent=2)
)

result = {
    "targets":len(summary),
    "control_period_s":DT,
    "samples":len(q),
    "duration_s":float((len(q)-1)*DT),
    "maximum_velocity_rad_s":
        float(np.abs(dq).max()),
    "maximum_acceleration_rad_s2":
        float(np.abs(ddq).max()),
    "continuous_reference":True,
    "nmpc_executed":False,
    "physical_grasp_validated":False,
    "physical_release_validated":False,
    "phases":report
}

(OUT/"summary.json").write_text(
    json.dumps(result,indent=2)
)

print("\n===== REFERENCE RESULT =====")

for key,value in result.items():

    if key!="phases":
        print(key,":",value)

print("Output:",OUT)
