import json
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser()

parser.add_argument(
    "--scan",
    default=(
        "results/active_scan_v11/"
        "scan_20261210_154223"
    )
)

args = parser.parse_args()

ROOT = Path(args.scan)

OUT = ROOT/"environment_v11"

OUT.mkdir(parents=True,exist_ok=True)

summary = json.loads(
    (ROOT/"summary.json").read_text()
)

assert summary["all_13_views_passed"]

registry = json.loads(
    (ROOT/"semantic_registry.json").read_text()
)

registry = {
    int(k):v
    for k,v in registry["objects"].items()
}

with np.load(
    ROOT/"semantic_map.npz"
) as data:

    points = data["points"].copy()
    labels = data["labels"].copy()
    ids = data["object_ids"].copy()

    assert str(data["scene_version"]) == "V11"

assert len(points)==len(labels)==len(ids)

assert np.isfinite(points).all()

PADDING = 0.008

models = {
    "tomatoes":[],
    "rigid_capsules":[],
    "semi_flexible_capsules":[],
    "soft_regions":[],
    "tension_segments":[],
    "attachment_objects":[],
    "hard_boxes":[],
    "unknown_boxes":[]
}

covered = np.zeros(
    len(points),dtype=bool
)


def segment_distance(x,a,b):

    ab = b-a

    t = np.clip(
        (x-a)@ab /
        max(ab@ab,1e-12),
        0,1
    )

    return np.linalg.norm(
        x-a-t[:,None]*ab,
        axis=1
    )


def grouped_indices(indices,keys):

    _,inv = np.unique(
        keys,axis=0,
        return_inverse=True
    )

    order = np.argsort(inv)

    splits = np.flatnonzero(
        np.diff(inv[order])
    )+1

    return [
        indices[group]
        for group in np.split(
            order,splits
        )
        if len(group)
    ]


def build_boxes(
    indices,voxel,category,
    padding=PADDING
):

    output = []

    if not len(indices):
        return output

    keys = np.floor(
        points[indices]/voxel
    ).astype(np.int64)

    groups = grouped_indices(
        indices,keys
    )

    for i,group in enumerate(groups):

        xyz = points[group]

        lo = xyz.min(axis=0)-padding
        hi = xyz.max(axis=0)+padding

        assert np.all(xyz>=lo)
        assert np.all(xyz<=hi)

        output.append({
            "id":f"{category}_{i:05d}",
            "category":category,
            "kind":"box",
            "center_m":((lo+hi)/2).tolist(),
            "half_extents_m":(
                (hi-lo)/2
            ).tolist(),
            "lower_m":lo.tolist(),
            "upper_m":hi.tolist(),
            "observed_points":len(group)
        })

        covered[group] = True

    return output


# ==========================================
# 1. TOMATO GEOMETRY
# ==========================================

print("\n===== TOMATO MODEL =====")

tomato_ids = np.unique(
    ids[labels==1]
)

for i,oid in enumerate(tomato_ids):

    mask = (labels==1)&(ids==oid)

    xyz = points[mask]

    record = registry[int(oid)]

    # Simulation registry center is used
    # as an explicit geometry prior.

    center = np.asarray(
        record["center_m"],float
    )

    physical_radius = float(
        record["radius_m"]
    )

    observed_radius = float(
        np.linalg.norm(
            xyz-center,axis=1
        ).max()
    )

    radius = max(
        1.05*physical_radius,
        observed_radius
    )

    # Axis-aligned ellipsoid envelope.

    axes = np.array([
        radius,radius,
        max(
            physical_radius*0.90,
            np.abs(
                xyz[:,2]-center[2]
            ).max()
        )
    ])

    normalized = np.linalg.norm(
        (xyz-center)/axes,
        axis=1
    )

    axes *= max(
        1.0,float(normalized.max())
    )

    assert np.all(
        np.linalg.norm(
            (xyz-center)/axes,
            axis=1
        )<=1+1e-9
    )

    item = {
        "id":f"T{i+1}",
        "scene_object_id":int(oid),
        "scene_name":record.get(
            "target_name"
        ),
        "center_m":center.tolist(),
        "semi_axes_m":axes.tolist(),
        "radius_m":float(axes.max()),
        "physical_radius_m":
            physical_radius,
        "observed_points":len(xyz),
        "simulation_prior_used":True
    }

    models["tomatoes"].append(item)

    covered[mask] = True

    print(
        item["id"],
        "| Object:",int(oid),
        "| Points:",len(xyz),
        "| Axes mm:",
        np.round(axes*1000,3)
    )


# ==========================================
# 2. RIGID / SEMI-FLEXIBLE / TENSION
# ==========================================

print("\n===== SEGMENT GEOMETRY =====")

for label,category,model_key in [
    (3,"rigid","rigid_capsules"),
    (6,"semi_flexible",
       "semi_flexible_capsules"),
    (7,"tension","tension_segments")
]:

    for oid in np.unique(ids[labels==label]):

        mask = (
            (labels==label)
            & (ids==oid)
        )

        xyz = points[mask]

        record = registry.get(
            int(oid),{}
        )

        required = [
            "a_m","b_m","radius_m"
        ]

        if not all(
            key in record
            for key in required
        ):

            # Preserve unsupported geometry
            # through fallback boxes later.

            continue

        a = np.asarray(record["a_m"])
        b = np.asarray(record["b_m"])

        length = float(
            np.linalg.norm(b-a)
        )

        physical_radius = float(
            record["radius_m"]
        )

        if length<=1e-9:
            continue

        residual = segment_distance(
            xyz,a,b
        )

        radius = max(
            physical_radius,
            float(residual.max())
        )+PADDING

        item = {
            "id":f"{category}_{int(oid)}",
            "object_id":int(oid),
            "category":category,
            "kind":"rigid",
            "subtype":record.get(
                "subtype","unknown"
            ),
            "a_m":a.tolist(),
            "b_m":b.tolist(),
            "radius_m":radius,
            "physical_radius_m":
                physical_radius,
            "length_m":length,
            "observed_points":len(xyz),
            "max_residual_mm":
                float(residual.max()*1000),
            "geometry_source":
                "registry_prior_and_RGBD",
            "contact_enabled":False
        }

        if label==6:

            I = (
                np.pi*physical_radius**4/4
            )

            # Illustrative material sensitivity.
            # Not calibrated biological properties.

            E_cases = [
                1e6,10e6,100e6
            ]

            item.update({
                "area_moment_m4":float(I),
                "effective_length_m":None,
                "stiffness_N_per_m":None,
                "stiffness_calibrated":False,
                "beam_sensitivity":[
                    {
                        "assumed_E_Pa":E,
                        "assumed_length_m":length,
                        "illustrative_k_N_per_m":
                            float(
                                3*E*I/length**3
                            )
                    }
                    for E in E_cases
                ],
                "constraint_mode":
                    "hard_until_calibrated"
            })

        elif label==7:

            item.update({
                "tension_N":None,
                "constraint_mode":"hard",
                "stiffness_calibrated":False
            })

        assert np.all(
            residual<=radius+1e-9
        )

        models[model_key].append(item)

        covered[mask] = True

    print(
        category,
        "| Capsules:",
        len(models[model_key])
    )


# ==========================================
# 3. FLEXIBLE LEAF REGIONS
# ==========================================

print("\n===== FLEXIBLE MODEL =====")

indices = np.flatnonzero(labels==2)

keys = np.column_stack([
    np.floor(
        points[indices]/0.060
    ).astype(np.int64),
    ids[indices]
])

groups = grouped_indices(
    indices,keys
)

for i,group in enumerate(groups):

    xyz = points[group]

    center = xyz.mean(axis=0)

    normal = None

    if len(xyz)>=5:

        X = xyz-center

        covariance = (
            X.T@X/len(xyz)
        )

        values,vectors = (
            np.linalg.eigh(covariance)
        )

        if values[1]>1e-10:

            normal = (
                vectors[:,0].tolist()
            )

    lo = xyz.min(axis=0)-PADDING
    hi = xyz.max(axis=0)+PADDING

    # Keep the original leaf-spring
    # stiffness range as an assumed prior.

    stiffness = 12.2

    models["soft_regions"].append({
        "id":f"LEAF_{i:05d}",
        "object_id":int(ids[group[0]]),
        "category":"soft",
        "kind":"box",
        "center_m":((lo+hi)/2).tolist(),
        "half_extents_m":(
            (hi-lo)/2
        ).tolist(),
        "normal":normal,
        "stiffness_N_per_m":stiffness,
        "stiffness_source":
            "assumed_baseline",
        "stiffness_calibrated":False,
        "contact_enabled":False,
        "observed_points":len(group)
    })

    covered[group] = True

print(
    "Flexible regions:",
    len(models["soft_regions"])
)


# ==========================================
# 4. ATTACHMENT OBJECTS
# ==========================================

print("\n===== HARVEST ATTACHMENTS =====")

for oid in np.unique(ids[labels==8]):

    indices = np.flatnonzero(
        (labels==8)&(ids==oid)
    )

    xyz = points[indices]

    lo = xyz.min(axis=0)-PADDING
    hi = xyz.max(axis=0)+PADDING

    models["attachment_objects"].append({
        "id":f"ATTACHMENT_{int(oid)}",
        "object_id":int(oid),
        "category":"attachment",
        "kind":"box",
        "lower_m":lo.tolist(),
        "upper_m":hi.tolist(),
        "center_m":((lo+hi)/2).tolist(),
        "half_extents_m":(
            (hi-lo)/2
        ).tolist(),
        "observed_points":len(xyz)
    })

    covered[indices] = True

print(
    "Attachment objects:",
    len(models["attachment_objects"])
)


# ==========================================
# 5. HARD ENVIRONMENT AND FALLBACK
# ==========================================

models["hard_boxes"] = build_boxes(
    np.flatnonzero(labels==4),
    voxel=0.040,
    category="HARD"
)

models["unknown_boxes"] = build_boxes(
    np.flatnonzero(~covered),
    voxel=0.020,
    category="UNKNOWN"
)

assert covered.all()


# ==========================================
# 6. SAVE RESULTS
# ==========================================

counts = {
    key:len(value)
    for key,value in models.items()
}

result = {
    "scene_version":"V11",
    "source_scan":str(ROOT),
    "coordinate_frame":"robot_base",
    "semantic_source":
        "PyBullet instance registry",
    "geometry_padding_m":PADDING,
    "simulation_geometry_priors_used":True,
    "free_space_validated":False,
    "physical_contact_validated":False,
    "nmpc_executed":False,
    "model_counts":counts,
    "observed_points":len(points),
    "uncovered_points":
        int((~covered).sum()),
    **models
}

(OUT/"environment_model.json").write_text(
    json.dumps(result,indent=2)
)

print("\n===== V11 ENVIRONMENT RESULT =====")

for key,count in counts.items():

    print(key,":",count)

print("Total models:",sum(counts.values()))

print("Observed points:",len(points))

print("Uncovered points:",int((~covered).sum()))

print("Point coverage: PASS")

print("Physical stiffness calibrated: False")


# ==========================================
# 7. VISUALIZATION
# ==========================================

fig = plt.figure(figsize=(15,9))

ax = fig.add_subplot(
    111,projection="3d"
)

colors = {
    0:"#999999",
    1:"#cf4337",
    2:"#659c54",
    3:"#547fb5",
    4:"#666666",
    6:"#e2a13a",
    7:"#9467bd",
    8:"#a9b83e"
}

names = {
    0:"Unknown",
    1:"Tomato",
    2:"Flexible",
    3:"Rigid",
    4:"Hard environment",
    6:"Semi-flexible",
    7:"Tension",
    8:"Attachment"
}

for label,color in colors.items():

    xyz = points[labels==label]

    if not len(xyz):
        continue

    if len(xyz)>15000:

        xyz = xyz[
            np.linspace(
                0,len(xyz)-1,
                15000,dtype=int
            )
        ]

    ax.scatter(
        *xyz.T,
        s=1,
        alpha=0.20,
        color=color,
        label=names[label]
    )

for key,color in [
    ("rigid_capsules","#547fb5"),
    ("semi_flexible_capsules","#e2a13a"),
    ("tension_segments","#9467bd")
]:

    for item in models[key]:

        a = np.asarray(item["a_m"])
        b = np.asarray(item["b_m"])

        xyz = np.vstack([a,b])

        ax.plot(
            *xyz.T,
            color=color,
            linewidth=1.6
        )

for item in models["tomatoes"]:

    c = np.asarray(item["center_m"])
    a,b,d = item["semi_axes_m"]

    u,v = np.meshgrid(
        np.linspace(0,2*np.pi,32),
        np.linspace(0,np.pi,20)
    )

    x = c[0]+a*np.cos(u)*np.sin(v)
    y = c[1]+b*np.sin(u)*np.sin(v)
    z = c[2]+d*np.cos(v)

    ax.plot_wireframe(
        x,y,z,
        color="#cf4337",
        linewidth=0.5
    )

    ax.text(
        c[0],c[1],c[2]+d+0.02,
        item["id"]
    )

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")

ax.set_box_aspect(
    [0.7,0.96,1.05]
)

ax.view_init(
    elev=20,azim=150
)

ax.legend(fontsize=8)

ax.set_title(
    "NTU LCL | V11 Multi-class Environment"
)

plt.tight_layout()

plt.savefig(
    OUT/"environment_model.png",
    dpi=180
)

plt.close(fig)

print("\nSaved:",OUT)
