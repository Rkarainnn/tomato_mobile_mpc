import json
import time
from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree


ROOT = Path(
    "results/active_scan_v11/"
    "scan_20261210_154223"
)

MODEL = (
    ROOT/"environment_v13_rgbd"
    /"environment_model.json"
)

OUT = ROOT/"harvest_v13_rgbd"

OUT.mkdir(parents=True,exist_ok=True)

START = time.perf_counter()

data = json.loads(MODEL.read_text())

assert data["model_version"]=="V13_RGBD"
assert not data["ground_truth_geometry_used"]
assert not data["simulation_registry_read"]

with np.load(
    ROOT/"semantic_map.npz",
    allow_pickle=False
) as scan:

    points = scan["points"].copy()
    labels = scan["labels"].copy()
    ids = scan["object_ids"].copy()


# General geometric thresholds.
# No scene-specific coordinates.

ASSOCIATION_DISTANCE = 0.040
ASSOCIATION_MARGIN = 0.030
CUT_DISTANCE = 0.012

PAYLOAD_PADDING = 0.003
ATTACHMENT_VOXEL = 0.005

targets = {
    x["id"]:x
    for x in data["tomatoes"]
}

branches = data["semi_flexible_capsules"]

attachments = {}
results = {}


def segment_distance(x,a,b):

    x = np.asarray(x,float)
    a = np.asarray(a,float)
    b = np.asarray(b,float)

    ab = b-a

    t = np.clip(
        (x-a)@ab/max(ab@ab,1e-12),
        0,1
    )

    return np.linalg.norm(
        x-a-t[:,None]*ab,
        axis=1
    )


def pca(xyz):

    center = xyz.mean(axis=0)

    X = xyz-center

    values,vectors = np.linalg.eigh(
        X.T@X/max(len(X),1)
    )

    order = np.argsort(values)[::-1]

    return (
        center,
        values[order],
        vectors[:,order]
    )


def ellipsoid_distance(xyz,target):

    c = np.asarray(
        target["center_m"]
    )

    axes = np.asarray(
        target["fitted_semi_axes_m"]
    )

    normalized = np.linalg.norm(
        (xyz-c)/axes,
        axis=1
    )

    # Approximate signed distance.
    # Not exact ellipsoid SDF.

    return (
        normalized-1
    )*axes.min()


# ==========================================
# 1. ATTACHMENT INSTANCE ASSOCIATION
# ==========================================

print("\n===== RGB-D INSTANCE ASSOCIATION =====")

for oid in np.unique(ids[labels==8]):

    oid = int(oid)

    xyz = points[
        (labels==8)&(ids==oid)
    ]

    if len(xyz)<3:
        continue

    center,values,vectors = pca(xyz)

    linearity = (
        values[0]-values[1]
    )/max(values[0],1e-12)

    scores = []

    for tid,target in targets.items():

        d = ellipsoid_distance(
            xyz,target
        )

        score = float(
            np.median(np.abs(d))
        )

        scores.append(
            (score,tid)
        )

    scores.sort()

    best_score,owner = scores[0]

    second_score = (
        scores[1][0]
        if len(scores)>1
        else np.inf
    )

    margin = second_score-best_score

    accepted = (
        best_score<=ASSOCIATION_DISTANCE
        and margin>=ASSOCIATION_MARGIN
    )

    kind = (
        "stem_candidate"
        if linearity>0.80
        else "calyx_candidate"
    )

    attachments[oid] = {
        "object_id":oid,
        "owner":owner if accepted else None,
        "kind":kind,
        "linearity":float(linearity),
        "association_score_m":best_score,
        "association_margin_m":
            float(margin)
            if np.isfinite(margin)
            else None,
        "observed_points":len(xyz),
        "association_accepted":bool(accepted)
    }

    print(
        "Object:",oid,
        "|",kind,
        "| Owner:",attachments[oid]["owner"],
        "| Score mm:",
        round(best_score*1000,3),
        "| Margin mm:",
        round(margin*1000,3)
    )


# ==========================================
# 2. PAYLOAD FROM OBSERVED GEOMETRY
# ==========================================

def sphere(name,center,radius):

    return {
        "name":name,
        "a_m":np.asarray(center).tolist(),
        "b_m":np.asarray(center).tolist(),
        "radius_m":float(radius)
    }


def calyx_spheres(xyz):

    keys = np.floor(
        xyz/ATTACHMENT_VOXEL
    ).astype(np.int64)

    _,inv = np.unique(
        keys,
        axis=0,
        return_inverse=True
    )

    parts = []

    for i in np.unique(inv):

        group = xyz[inv==i]

        c = group.mean(axis=0)

        r = float(
            np.linalg.norm(
                group-c,axis=1
            ).max()
        )+PAYLOAD_PADDING

        parts.append(
            sphere(
                f"calyx_{i}",
                c,r
            )
        )

    return parts


print("\n===== RGB-D HARVEST GEOMETRY =====")

for tid,target in targets.items():

    print("\nTarget:",tid)

    owned = [
        row for row in attachments.values()
        if row["owner"]==tid
    ]


    # Joint classification using observed
    # ellipsoid surface distance.

    if len(owned) == 2:

        ranked = sorted(
            owned,
            key=lambda x:x["association_score_m"]
        )

        separation = (
            ranked[1]["association_score_m"]
            -ranked[0]["association_score_m"]
        )

        if separation >= 0.005:

            ranked[0]["kind"] = "calyx_candidate"
            ranked[1]["kind"] = "stem_candidate"

            print(
                "Joint classification:",
                "PASS",
                "| Separation mm:",
                round(separation*1000,3)
            )

    stems = [
        row for row in owned
        if row["kind"]=="stem_candidate"
    ]

    calyxes = [
        row for row in owned
        if row["kind"]=="calyx_candidate"
    ]

    result = {
        "target":tid,
        "geometry_source":"rgbd_only",
        "ground_truth_used":False,
        "status":"UNRESOLVED",
        "owned_object_candidates":[
            row["object_id"]
            for row in owned
        ]
    }

    results[tid] = result

    # Never force an association.

    if len(stems)!=1 or len(calyxes)!=1:

        result["reason"] = (
            "Ambiguous attachment ownership"
        )

        print(result["reason"])

        continue

    stem_id = stems[0]["object_id"]
    calyx_id = calyxes[0]["object_id"]

    stem_points = points[
        (labels==8)&(ids==stem_id)
    ]

    calyx_points = points[
        (labels==8)&(ids==calyx_id)
    ]

    fruit_points = points[
        (labels==1)&
        (ids==target["scene_object_id"])
    ]

    fruit_center = np.asarray(
        target["center_m"]
    )

    # Fit the observed stem axis.

    c,values,vectors = pca(stem_points)

    direction = vectors[:,0]

    projection = (
        stem_points-c
    )@direction

    a = c+direction*projection.min()
    b = c+direction*projection.max()

    # Orient the stem from fruit
    # toward the supporting branch.

    if (
        np.linalg.norm(a-fruit_center)
        >
        np.linalg.norm(b-fruit_center)
    ):

        a,b = b,a

    stem_length = float(
        np.linalg.norm(b-a)
    )

    stem_radius = float(
        segment_distance(
            stem_points,a,b
        ).max()
    )+PAYLOAD_PADDING

    cut_candidate = b.copy()

    parts = []

    # Fruit ellipsoid is converted into
    # a conservative sphere for the
    # existing capsule collision module.

    fruit_radius = max(
        float(target["radius_m"]),
        float(
            np.linalg.norm(
                fruit_points-fruit_center,
                axis=1
            ).max()
        )+PAYLOAD_PADDING
    )

    parts.append(
        sphere(
            "fruit",
            fruit_center,
            fruit_radius
        )
    )

    parts.append({
        "name":"stem",
        "a_m":a.tolist(),
        "b_m":b.tolist(),
        "radius_m":stem_radius
    })

    parts.extend(
        calyx_spheres(calyx_points)
    )

    # ======================================
    # 3. FIND SUPPORT BRANCH CANDIDATES
    # ======================================

    candidates = []

    for branch in branches:

        aa = np.asarray(branch["a_m"])
        bb = np.asarray(branch["b_m"])

        centerline_distance = float(
            segment_distance(
                cut_candidate[None,:],
                aa,bb
            )[0]
        )

        surface_distance = max(
            0.0,
            centerline_distance
            -branch["radius_m"]
        )

        if surface_distance>CUT_DISTANCE:
            continue

        branch_points = points[
            (labels==6)&
            (ids==branch["object_id"])
        ]

        if not len(branch_points):
            continue

        observed_distance = float(
            np.linalg.norm(
                branch_points-cut_candidate,
                axis=1
            ).min()
        )

        if observed_distance>CUT_DISTANCE:
            continue

        candidates.append({
            "model_id":branch["id"],
            "object_id":branch["object_id"],
            "centerline_distance_mm":
                centerline_distance*1000,
            "observed_distance_mm":
                observed_distance*1000
        })

    candidates.sort(
        key=lambda x:x["observed_distance_mm"]
    )

    # Group different capsule segments
    # belonging to the same instance.

    unique_candidates = {}

    for row in candidates:

        oid = row["object_id"]

        if oid not in unique_candidates:

            unique_candidates[oid] = row

    unique_candidates = list(
        unique_candidates.values()
    )

    selected = None

    if len(unique_candidates)==1:

        selected = unique_candidates[0]

    elif len(unique_candidates)>1:

        margin = (
            unique_candidates[1]
            ["observed_distance_mm"]
            -
            unique_candidates[0]
            ["observed_distance_mm"]
        )

        if margin>=5.0:

            selected = unique_candidates[0]

    # ======================================
    # 4. OBSERVED PAYLOAD COVERAGE
    # ======================================

    observed_payload = np.concatenate([
        fruit_points,
        stem_points,
        calyx_points
    ],axis=0)

    covered = np.zeros(
        len(observed_payload),
        dtype=bool
    )

    for part in parts:

        covered |= (
            segment_distance(
                observed_payload,
                np.asarray(part["a_m"]),
                np.asarray(part["b_m"])
            )<=part["radius_m"]+1e-9
        )

    assert covered.all()

    stem_calyx_distance = float(
        cKDTree(calyx_points)
        .query(stem_points,k=1)[0].min()
    )

    result.update({
        "fruit_object_id":
            target["scene_object_id"],
        "stem_object_id":stem_id,
        "calyx_object_id":calyx_id,
        "fruit_center_m":
            fruit_center.tolist(),
        "fruit_collision_radius_m":
            fruit_radius,
        "stem_length_m":stem_length,
        "stem_collision_radius_m":
            stem_radius,
        "stem_calyx_distance_mm":
            stem_calyx_distance*1000,
        "estimated_cut_point_m":
            cut_candidate.tolist(),
        "branch_candidates":
            unique_candidates,
        "selected_branch_candidate":
            selected,
        "payload_parts":parts,
        "payload_part_count":len(parts),
        "observed_payload_points":
            len(observed_payload),
        "uncovered_payload_points":
            int((~covered).sum()),
        "ownership_verified":False,
        "physical_cut_verified":False,
        "ready_to_remove_objects":False
    })

    result["status"] = (
        "INTERFACE_CANDIDATE"
        if selected is not None
        and stem_calyx_distance<=0.012
        else "INTERFACE_UNRESOLVED"
    )

    print("Fruit object:",result["fruit_object_id"])
    print("Stem object:",stem_id)
    print("Calyx object:",calyx_id)

    print(
        "Estimated stem length:",
        round(stem_length*1000,3),
        "mm"
    )

    print(
        "Estimated cut point:",
        np.round(cut_candidate,5)
    )

    print(
        "Branch candidates:",
        unique_candidates
    )

    print(
        "Selected branch:",
        selected
    )

    print(
        "Payload parts:",
        len(parts)
    )

    print(
        "Uncovered payload points:",
        int((~covered).sum())
    )

    print("Status:",result["status"])


# ==========================================
# 5. EXPORT
# ==========================================

report = {
    "version":"V13_RGBD_HARVEST",
    "geometry_source":"rgbd_only",
    "semantic_source":
        "simulated semantic and instance masks",
    "ground_truth_geometry_used":False,
    "simulation_registry_read":False,
    "coordinate_frame":"robot_base",
    "parameters":{
        "association_distance_m":
            ASSOCIATION_DISTANCE,
        "association_margin_m":
            ASSOCIATION_MARGIN,
        "cut_search_distance_m":
            CUT_DISTANCE,
        "payload_padding_m":
            PAYLOAD_PADDING,
        "attachment_voxel_m":
            ATTACHMENT_VOXEL
    },
    "attachment_associations":attachments,
    "targets":results,
    "physical_cut_verified":False,
    "nmpc_executed":False,
    "runtime_s":time.perf_counter()-START
}

(OUT/"harvest_model.json").write_text(
    json.dumps(report,indent=2)
)

print("\n===== V13 RGB-D HARVEST RESULT =====")

for tid,row in results.items():

    print(
        tid,
        "|",row["status"],
        "| Payload parts:",
        row.get("payload_part_count",0),
        "| Uncovered:",
        row.get("uncovered_payload_points")
    )

print(
    "Interface candidates:",
    sum(
        row["status"]=="INTERFACE_CANDIDATE"
        for row in results.values()
    ),
    "/",len(results)
)

print("Ground truth geometry used: False")
print("Simulation registry read: False")

print(
    "Runtime:",
    round(time.perf_counter()-START,3),
    "s"
)

print("Output:",OUT)
