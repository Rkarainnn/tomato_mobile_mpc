import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path("results")

SCAN = ROOT/"active_scan_v2/scan_20261209_170537"

MAP = SCAN/"tomato_model_13_views/semantic_map.npz"

OUT = ROOT/"harvest_object_ownership"
OUT.mkdir(parents=True,exist_ok=True)

registry = json.loads(
    (ROOT/"harvest_object_registry/registry.json")
    .read_text()
)

with np.load(MAP) as data:
    original = {k:data[k] for k in data.files}

xyz = original["points"]
labels = original["labels"]

voxel = float(original["voxel_size"])

all_points = []
all_labels = []
all_ids = []

# Keep the original 13 scan views.
for i in range(13):

    path = SCAN/f"S{i}/scan.npz"

    with np.load(path) as data:

        pts = data["points"]
        lab = data["labels"].reshape(-1)
        ids = data["object_ids"].reshape(-1)

        assert len(pts)==len(lab)==len(ids)

        all_points.append(pts)
        all_labels.append(lab)
        all_ids.append(ids)

points = np.concatenate(all_points)
classes = np.concatenate(all_labels)
ids = np.concatenate(all_ids)

print("Raw observations:",len(points))
print("Fused points:",len(xyz))
print("Voxel size (mm):",voxel*1000)

# Validate reconstructed body IDs.
for name,row in registry.items():

    fruit_id = row["fruit_id"]
    c = np.asarray(row["center_m"])
    r = row["radius_m"]

    mask = (ids==fruit_id)

    assert mask.any(),name

    fruit = points[mask]

    distance = np.linalg.norm(
        fruit-c,axis=1
    )

    label_match = np.mean(
        classes[mask]==1
    )

    spatial_match = np.mean(
        distance<=r*1.1+0.003
    )

    print(
        name,
        "| Label match:",round(label_match,4),
        "| Spatial match:",round(spatial_match,4)
    )

    assert label_match>0.99,name
    assert spatial_match>0.99,name

# Only recover ownership for unknown points.
unknown = classes==0

raw_points = points[unknown]
raw_ids = ids[unknown]

grid = np.floor(
    raw_points/voxel
).astype(np.int64)

# A voxel is assigned an object ID only
# when every observation agrees.
keys,inverse = np.unique(
    grid,axis=0,return_inverse=True
)

min_id = np.full(
    len(keys),np.iinfo(np.int64).max,
    dtype=np.int64
)

max_id = np.full(
    len(keys),-1,dtype=np.int64
)

np.minimum.at(min_id,inverse,raw_ids)
np.maximum.at(max_id,inverse,raw_ids)

lookup = {
    tuple(k):int(a) if a==b else -1
    for k,a,b in zip(keys,min_id,max_id)
}

owner = np.full(
    len(xyz),-1,dtype=np.int64
)

unknown_idx = np.flatnonzero(labels==0)

for i in unknown_idx:

    key = tuple(
        np.floor(xyz[i]/voxel)
        .astype(np.int64)
    )

    owner[i] = lookup.get(key,-1)

# Require spatial support from the
# original point observations.
tree = cKDTree(raw_points)

distance,_ = tree.query(
    xyz[unknown_idx]
)

unsupported = distance > (
    np.sqrt(3)*voxel+1e-8
)

owner[unknown_idx[unsupported]] = -1

movable_owner = np.zeros(
    len(xyz),dtype=np.int8
)

report = {}

for i,name in enumerate("ABCD",1):

    row = registry[name]

    calyx_mask = (
        (labels==0)
        & (owner==row["calyx_id"])
    )

    stem_mask = (
        (labels==0)
        & (owner==row["stem_id"])
    )

    movable = calyx_mask|stem_mask

    movable_owner[movable] = i

    report[f"T{i}"] = {
        "calyx_points":int(calyx_mask.sum()),
        "stem_points":int(stem_mask.sum()),
        "movable_unknown_points":int(movable.sum())
    }

original["recovered_object_ids"] = owner
original["movable_owner"] = movable_owner

np.savez_compressed(
    OUT/"semantic_map_owned.npz",
    **original
)

summary = {
    "original_points":len(xyz),
    "unknown_points":int((labels==0).sum()),
    "unresolved_unknown_points":
        int(((labels==0)&(owner==-1)).sum()),
    "movable_unknown_points":
        int((movable_owner>0).sum()),
    "scan_views":13,
    "simulation_ground_truth_used":True,
    "targets":report
}

(OUT/"summary.json").write_text(
    json.dumps(summary,indent=2)
)

print("\n===== OWNERSHIP RECOVERY =====")
print(json.dumps(summary,indent=2))
