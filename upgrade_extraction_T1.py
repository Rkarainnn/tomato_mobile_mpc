import json
from pathlib import Path

import numpy as np
import casadi as ca

R = Path("results")
OUT = R/"harvest_extraction_v2/T1"
OUT.mkdir(parents=True,exist_ok=True)

def read(path):
    return json.loads((R/path).read_text())

compound = read(
    "harvest_compound_payload/validation.json"
)["T1"]

compact = read(
    "harvest_compact_model/model.json"
)["T1"]

registry = read(
    "harvest_object_registry/registry.json"
)["A"]

payload = read(
    "harvest_payload/validation.json"
)["T1"]

# Original eight geometric primitives.
parts = [
    dict(x) for x in compound["parts"]
    if not x["name"].startswith("observed_")
]

assert len(parts)==8

with np.load(
    R/"harvest_object_ownership/semantic_map_owned.npz"
) as data:

    mask = data["movable_owner"]==1

    points = data["points"][mask]

    ids = data["recovered_object_ids"][mask]

KIN = R/"tool_kinematics_v2"

fp = ca.Function.load(
    str(KIN/"flange_position.casadi")
)

fr = ca.Function.load(
    str(KIN/"flange_rotation.casadi")
)

q = np.asarray(payload["pick_q_rad"])

pos = np.asarray(fp(q)).reshape(3)

rot = np.asarray(fr(q)).reshape(3,3)

pts = (points-pos)@rot


def distance(pts,part):

    a = np.asarray(part["a_local_m"])
    b = np.asarray(part["b_local_m"])

    ab = b-a

    t = np.clip(
        (pts-a)@ab/max(ab@ab,1e-12),
        0,1
    )

    return np.linalg.norm(
        pts-a-t[...,None]*ab,
        axis=-1
    )


# Assign uncovered observations to their
# corresponding physical components.
for pt,oid in zip(pts,ids):

    d = np.array([
        distance(pt[None,:],x)[0]
        for x in parts
    ])

    radii = np.array([
        x["radius_m"] for x in parts
    ])

    if np.any(d<=radii+1e-8):
        continue

    if oid==registry["calyx_id"]:

        candidates = [
            i for i,x in enumerate(parts)
            if x["name"].startswith("calyx_")
        ]

    elif oid==registry["stem_id"]:

        candidates = [
            i for i,x in enumerate(parts)
            if x["name"]=="stem"
        ]

    else:

        raise RuntimeError(
            "Unexpected movable object"
        )

    k = min(
        candidates,
        key=lambda i:d[i]-radii[i]
    )

    # Preserve the previous extra-sphere
    # padding for uncovered observations.
    parts[k]["radius_m"] = float(
        max(radii[k],d[k]+0.003)
    )


covered = np.zeros(
    len(pts),dtype=bool
)

for part in parts:

    covered |= (
        distance(pts,part)
        <=part["radius_m"]+1e-8
    )

assert covered.all()

compact["parts"] = parts
compact["payload_capsules"] = len(parts)
compact["total_capsules"] = 9+len(parts)

(OUT/"payload_model.json").write_text(
    json.dumps(compact,indent=2)
)

print("\n===== PRECISION PAYLOAD V2 =====")
print("Payload parts:",len(parts))
print("Total parts:",9+len(parts))
print("Coverage:",covered.mean()*100,"%")

for part in parts:

    print(
        part["name"],
        "| Radius:",
        round(part["radius_m"]*1000,3),
        "mm"
    )

# Generate a separate extraction program.
source = Path(
    "harvest_extraction_T1.py"
).read_text()

old = (
    'compact = read('
    '"harvest_compact_model/model.json")["T1"]'
)

new = (
    'compact = read('
    '"harvest_extraction_v2/T1/payload_model.json")'
)

assert old in source

source = source.replace(old,new)

assert 'R/"harvest_extraction/T1"' in source

source = source.replace(
    'R/"harvest_extraction/T1"',
    'R/"harvest_extraction_v2/T1"'
)

# Save detailed start-state blockers for
# checking actual obstacle ownership.
anchor = "    bad,initial_cut = evaluate(q_pick)"

assert anchor in source

source = source.replace(
    anchor,
    anchor+'''

    start_details = []

    for key,d in sorted(
        bad.items(),key=lambda x:x[1]
    ):

        start_details.append({
            "pair":key,
            "distance_mm":float(d*1000)
        })

    (OUT/"start_blockers.json").write_text(
        json.dumps(start_details,indent=2)
    )
'''
)

filename = Path(
    "harvest_extraction_T1_v2.py"
)

filename.write_text(source)

print("\\nGenerated:",filename)
