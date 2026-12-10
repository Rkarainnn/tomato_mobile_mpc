import json
import time
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import least_squares
from sklearn.cluster import DBSCAN


# ==========================================
# 1. CONFIGURATION
# ==========================================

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

OUT = ROOT/"environment_v13_rgbd"

OUT.mkdir(parents=True,exist_ok=True)

START = time.perf_counter()

RNG = np.random.default_rng(42)

# General reconstruction parameters.
# These are not scene geometry parameters.

VOXEL = 0.003
PADDING = 0.003
LINE_THRESHOLD = 0.008
MIN_SEGMENT_POINTS = 12
BRANCH_SEGMENT_LENGTH = 0.040
LEAF_VOXEL = 0.060
UNKNOWN_VOXEL = 0.020
ATTACHMENT_VOXEL = 0.005

# Read observation data only.

with np.load(
    ROOT/"semantic_map.npz",
    allow_pickle=False
) as data:

    points = data["points"].copy()
    labels = data["labels"].copy()
    ids = data["object_ids"].copy()

    camera_positions = (
        data["camera_positions"].copy()
    )

assert len(points)==len(labels)==len(ids)
assert np.isfinite(points).all()

covered = np.zeros(
    len(points),dtype=bool
)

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

fit_reports = []

print("\n===== V13 RGB-D RECONSTRUCTION =====")

print("Input points:",len(points))
print("Camera views:",len(camera_positions))
print("Geometry source: RGB-D point cloud only")
print("Ground truth geometry: DISABLED")


# ==========================================
# 2. GEOMETRIC UTILITIES
# ==========================================

def unit(v):

    return v/max(
        np.linalg.norm(v),1e-12
    )


def pca(xyz):

    center = xyz.mean(axis=0)

    X = xyz-center

    covariance = (
        X.T@X/max(len(X),1)
    )

    values,vectors = np.linalg.eigh(
        covariance
    )

    order = np.argsort(values)[::-1]

    return (
        center,
        values[order],
        vectors[:,order]
    )


def segment_distance(xyz,a,b):

    ab = b-a

    t = np.clip(
        (xyz-a)@ab
        /max(ab@ab,1e-12),
        0,1
    )

    return np.linalg.norm(
        xyz-a-t[:,None]*ab,
        axis=1
    )


def groups(indices,keys):

    _,inverse = np.unique(
        keys,
        axis=0,
        return_inverse=True
    )

    order = np.argsort(inverse)

    splits = np.flatnonzero(
        np.diff(inverse[order])
    )+1

    return [
        indices[group]
        for group in np.split(
            order,splits
        )
        if len(group)
    ]


def box_model(
    indices,category,prefix,
    padding=PADDING
):

    xyz = points[indices]

    lo = xyz.min(axis=0)-padding
    hi = xyz.max(axis=0)+padding

    assert np.all(xyz>=lo)
    assert np.all(xyz<=hi)

    covered[indices] = True

    return {
        "id":prefix,
        "category":category,
        "kind":"box",
        "center_m":((lo+hi)/2).tolist(),
        "half_extents_m":(
            (hi-lo)/2
        ).tolist(),
        "lower_m":lo.tolist(),
        "upper_m":hi.tolist(),
        "observed_points":len(indices),
        "geometry_source":"rgbd_observations"
    }


def voxel_boxes(
    indices,voxel,category,prefix
):

    if len(indices)==0:
        return []

    keys = np.column_stack([
        np.floor(
            points[indices]/voxel
        ).astype(np.int64),
        ids[indices]
    ])

    output = []

    for i,group in enumerate(
        groups(indices,keys)
    ):

        item = box_model(
            group,
            category,
            f"{prefix}_{i:05d}"
        )

        item["object_id"] = int(
            ids[group[0]]
        )

        item["semantic_label"] = int(
            labels[group[0]]
        )

        output.append(item)

    return output


# ==========================================
# 3. TOMATO: DBSCAN + ELLIPSOID
# ==========================================

def fit_ellipsoid(xyz):

    lo = xyz.min(axis=0)
    hi = xyz.max(axis=0)

    span = np.maximum(
        hi-lo,2*VOXEL
    )

    center0 = (lo+hi)/2

    axes0 = span/2

    # Generic bounds derived from
    # observed cluster dimensions.

    max_span = float(span.max())

    minimum_axes = np.maximum(
        span*0.30,
        VOXEL
    )

    maximum_axes = np.full(
        3,max_span*2
    )

    lower = np.r_[
        lo-max_span,
        np.log(minimum_axes)
    ]

    upper = np.r_[
        hi+max_span,
        np.log(maximum_axes)
    ]

    x0 = np.r_[
        center0,
        np.log(axes0)
    ]

    x0 = np.clip(
        x0,lower+1e-9,upper-1e-9
    )

    def residual(x):

        c = x[:3]
        a = np.exp(x[3:])

        normalized = np.linalg.norm(
            (xyz-c)/a,
            axis=1
        )

        surface_error = (
            normalized-1
        )*a.mean()

        # Weak shape regularization
        # for partially observed fruit.

        regularization = (
            0.02
            *np.sqrt(len(xyz))
            *max_span
            *(
                np.log(a)
                -np.log(a).mean()
            )
        )

        return np.r_[
            surface_error,
            regularization
        ]

    result = least_squares(
        residual,
        x0,
        bounds=(lower,upper),
        loss="soft_l1",
        f_scale=0.003,
        max_nfev=200
    )

    c = result.x[:3]

    axes = np.exp(result.x[3:])

    normalized = np.linalg.norm(
        (xyz-c)/axes,
        axis=1
    )

    rms = float(
        np.sqrt(np.mean(
            ((normalized-1)*axes.mean())**2
        ))
    )

    # Expand only enough to cover
    # all points of the fitted cluster.

    envelope_scale = max(
        1.0,float(normalized.max())
    )

    collision_axes = (
        axes*envelope_scale+PADDING
    )

    assert np.all(
        np.linalg.norm(
            (xyz-c)/collision_axes,
            axis=1
        )<=1+1e-8
    )

    directions = xyz-c

    directions /= np.maximum(
        np.linalg.norm(
            directions,axis=1
        )[:,None],
        1e-12
    )

    # Observation coverage indicator.
    # It is not ground-truth accuracy.

    signs = directions>=0

    octants = (
        signs[:,0].astype(int)*4
        +signs[:,1].astype(int)*2
        +signs[:,2].astype(int)
    )

    observed_octants = len(
        np.unique(octants)
    )

    return (
        c,
        axes,
        collision_axes,
        rms,
        observed_octants,
        bool(result.success)
    )


print("\n===== TOMATO RECONSTRUCTION =====")

tomato_models = []

# Ideal instance IDs may separate
# different fruits, but their geometry
# is fitted from measured points.

for oid in np.unique(ids[labels==1]):

    indices = np.flatnonzero(
        (labels==1)&(ids==oid)
    )

    if len(indices)<30:
        continue

    xyz = points[indices]

    cluster = DBSCAN(
        eps=0.012,
        min_samples=8
    ).fit_predict(xyz)

    for label in np.unique(cluster):

        if label==-1:
            continue

        group = indices[
            cluster==label
        ]

        if len(group)<30:
            continue

        (
            center,
            axes,
            collision_axes,
            rms,
            octants,
            success
        ) = fit_ellipsoid(
            points[group]
        )

        if not success:
            continue

        item = {
            "scene_object_id":int(oid),
            "center_m":center.tolist(),
            "fitted_semi_axes_m":
                axes.tolist(),
            "semi_axes_m":
                collision_axes.tolist(),
            "radius_m":
                float(collision_axes.max()),
            "observed_points":len(group),
            "fit_rmse_mm":rms*1000,
            "observed_octants":octants,
            "geometry_source":
                "rgbd_dbscan_ellipsoid",
            "full_surface_verified":False,
            "simulation_prior_used":False
        }

        tomato_models.append(item)

        covered[group] = True

# Target numbering is based on
# reconstructed coordinates, not
# known scene target names.

tomato_models.sort(
    key=lambda x:(
        round(x["center_m"][0],1),
        x["center_m"][1],
        x["center_m"][2]
    )
)

for i,item in enumerate(tomato_models):

    item["id"] = f"T{i+1}"

    models["tomatoes"].append(item)

    print(
        item["id"],
        "| Center:",
        np.round(item["center_m"],4),
        "| Axes mm:",
        np.round(
            np.asarray(
                item["fitted_semi_axes_m"]
            )*1000,3
        ),
        "| RMSE mm:",
        round(item["fit_rmse_mm"],3),
        "| Octants:",
        item["observed_octants"],
        "/8"
    )


# ==========================================
# 4. RANSAC LINE FITTING
# ==========================================

def ransac_line(xyz):

    if len(xyz)<MIN_SEGMENT_POINTS:
        return None

    best_mask = None
    best_count = 0
    best_error = np.inf

    for _ in range(100):

        i,j = RNG.choice(
            len(xyz),
            size=2,
            replace=False
        )

        origin = xyz[i]

        vector = xyz[j]-xyz[i]

        if np.linalg.norm(vector)<0.010:
            continue

        direction = unit(vector)

        diff = xyz-origin

        along = diff@direction

        radial = np.linalg.norm(
            diff-along[:,None]*direction,
            axis=1
        )

        mask = radial<=LINE_THRESHOLD

        count = int(mask.sum())

        if count==0:
            continue

        error = float(
            radial[mask].mean()
        )

        if (
            count>best_count
            or (
                count==best_count
                and error<best_error
            )
        ):

            best_mask = mask
            best_count = count
            best_error = error

    if (
        best_mask is None
        or best_count<MIN_SEGMENT_POINTS
    ):

        return None

    return best_mask


def capsule_from_points(
    indices,category,prefix
):

    xyz = points[indices]

    center,values,vectors = pca(xyz)

    direction = vectors[:,0]

    projection = (
        xyz-center
    )@direction

    a = center+direction*projection.min()
    b = center+direction*projection.max()

    length = float(
        np.linalg.norm(b-a)
    )

    if length<0.005:
        return None

    radial = segment_distance(
        xyz,a,b
    )

    observed_radius = float(
        np.quantile(radial,0.95)
    )

    collision_radius = float(
        radial.max()+PADDING
    )

    assert np.all(
        radial<=collision_radius+1e-9
    )

    covered[indices] = True

    item = {
        "id":prefix,
        "object_id":int(ids[indices[0]]),
        "category":category,
        "kind":"rigid",
        "a_m":a.tolist(),
        "b_m":b.tolist(),
        "radius_m":collision_radius,
        "observed_radius_proxy_m":
            observed_radius,
        "length_m":length,
        "observed_points":len(indices),
        "line_rmse_mm":float(
            np.sqrt(
                np.mean(radial**2)
            )*1000
        ),
        "geometry_source":
            "rgbd_ransac_local_pca",
        "physical_radius_m":None,
        "radius_calibrated":False,
        "contact_enabled":False
    }

    return item


# ==========================================
# 5. RIGID / SEMI-FLEXIBLE / TENSION
# ==========================================

print("\n===== LINE AND BRANCH RECONSTRUCTION =====")

for label,category,key in [
    (3,"rigid","rigid_capsules"),
    (6,"semi_flexible",
       "semi_flexible_capsules"),
    (7,"tension","tension_segments")
]:

    instance_ids = np.unique(
        ids[labels==label]
    )

    for oid in instance_ids:

        indices = np.flatnonzero(
            (labels==label)&(ids==oid)
        )

        if len(indices)<MIN_SEGMENT_POINTS:
            continue

        xyz = points[indices]

        mask = ransac_line(xyz)

        if mask is None:
            continue

        inliers = indices[mask]

        if label==6:

            # Local PCA centerline segments.
            # Avoid treating an entire curved
            # branch as a single straight rod.

            center,values,vectors = pca(
                points[inliers]
            )

            projection = (
                points[inliers]-center
            )@vectors[:,0]

            keys = np.floor(
                (
                    projection
                    -projection.min()
                )/BRANCH_SEGMENT_LENGTH
            ).astype(int)

            segments = groups(
                inliers,
                keys[:,None]
            )

        else:

            segments = [inliers]

        for j,segment in enumerate(segments):

            if len(segment)<MIN_SEGMENT_POINTS:
                continue

            item = capsule_from_points(
                segment,
                category,
                f"{category}_{oid}_{j}"
            )

            if item is None:
                continue

            if label==6:

                item.update({
                    "effective_length_m":None,
                    "elastic_modulus_Pa":None,
                    "stiffness_N_per_m":None,
                    "stiffness_calibrated":False,
                    "constraint_mode":
                        "conservative_until_calibrated"
                })

            elif label==7:

                item.update({
                    "tension_N":None,
                    "constraint_mode":"hard"
                })

            models[key].append(item)

    print(
        category,
        "| Observed instances:",
        len(instance_ids),
        "| Capsules:",
        len(models[key])
    )


# ==========================================
# 6. FLEXIBLE LEAF: VOXEL + PCA
# ==========================================

print("\n===== FLEXIBLE RECONSTRUCTION =====")

indices = np.flatnonzero(labels==2)

keys = np.column_stack([
    np.floor(
        points[indices]/LEAF_VOXEL
    ).astype(np.int64),
    ids[indices]
])

for i,group in enumerate(
    groups(indices,keys)
):

    xyz = points[group]

    normal = None

    if len(xyz)>=5:

        center,values,vectors = pca(xyz)

        if values[1]>1e-10:

            normal = (
                vectors[:,2].tolist()
            )

    item = box_model(
        group,
        "soft",
        f"LEAF_{i:05d}"
    )

    item.update({
        "object_id":int(ids[group[0]]),
        "normal":normal,
        "stiffness_N_per_m":None,
        "stiffness_calibrated":False,
        "contact_enabled":False
    })

    models["soft_regions"].append(item)

print(
    "Leaf regions:",
    len(models["soft_regions"])
)


# ==========================================
# 7. FRUIT ATTACHMENTS
# ==========================================

print("\n===== ATTACHMENT RECONSTRUCTION =====")

attachment_summary = []

for oid in np.unique(ids[labels==8]):

    indices = np.flatnonzero(
        (labels==8)&(ids==oid)
    )

    xyz = points[indices]

    if len(xyz)<3:
        continue

    center,values,vectors = pca(xyz)

    projection = (
        xyz-center
    )@vectors[:,0]

    length = float(
        projection.max()
        -projection.min()
    )

    linearity = float(
        (values[0]-values[1])
        /max(values[0],1e-12)
    )

    # Geometry-based association candidate.
    # No access to true fruit ownership.

    distances = []

    for target in models["tomatoes"]:

        c = np.asarray(
            target["center_m"]
        )

        d = float(
            np.linalg.norm(
                xyz-c,axis=1
            ).min()
        )

        distances.append(
            (d,target["id"])
        )

    distances.sort()

    proposed_owner = (
        distances[0][1]
        if distances
        else None
    )

    shape = (
        "linear_candidate"
        if linearity>0.80
        else "surface_candidate"
    )

    attachment_summary.append({
        "object_id":int(oid),
        "shape":shape,
        "linearity":linearity,
        "observed_length_m":length,
        "proposed_owner":
            proposed_owner,
        "ownership_verified":False,
        "observed_points":len(xyz)
    })

    if shape=="linear_candidate":

        item = capsule_from_points(
            indices,
            "attachment",
            f"ATTACHMENT_{oid}"
        )

        if item is not None:

            item["proposed_owner"] = (
                proposed_owner
            )

            item["ownership_verified"] = False

            models[
                "attachment_objects"
            ].append(item)

    else:

        boxes = voxel_boxes(
            indices,
            ATTACHMENT_VOXEL,
            "attachment",
            f"ATTACHMENT_{oid}"
        )

        for item in boxes:

            item["proposed_owner"] = (
                proposed_owner
            )

            item["ownership_verified"] = False

        models[
            "attachment_objects"
        ].extend(boxes)

    print(
        "Instance:",int(oid),
        "| Shape:",shape,
        "| Candidate owner:",
        proposed_owner,
        "| Points:",len(xyz)
    )


# ==========================================
# 8. HARD SURFACE RECONSTRUCTION
# ==========================================

print("\n===== HARD ENVIRONMENT =====")

for oid in np.unique(ids[labels==4]):

    indices = np.flatnonzero(
        (labels==4)&(ids==oid)
    )

    if len(indices)==0:
        continue

    item = box_model(
        indices,
        "hard",
        f"HARD_{oid}"
    )

    item["object_id"] = int(oid)

    item["geometry_source"] = (
        "rgbd_observed_aabb"
    )

    models["hard_boxes"].append(item)

print(
    "Observed hard boxes:",
    len(models["hard_boxes"])
)


# ==========================================
# 9. PRESERVE ALL UNMODELED POINTS
# ==========================================

print("\n===== UNKNOWN AND FALLBACK =====")

# Includes unknown objects, RANSAC
# outliers, sparse segments and
# rejected tomato observations.

remaining = np.flatnonzero(~covered)

fallback_boxes = voxel_boxes(
    remaining,
    UNKNOWN_VOXEL,
    "unclassified",
    "UNKNOWN"
)

models["unknown_boxes"].extend(
    fallback_boxes
)

assert covered.all()

print(
    "Fallback observations:",
    len(remaining)
)

print(
    "Fallback boxes:",
    len(fallback_boxes)
)


# ==========================================
# 10. EXPORT
# ==========================================

counts = {
    key:len(value)
    for key,value in models.items()
}

report = {
    "model_version":"V13_RGBD",
    "scene_version":"V11",
    "source_scan":str(ROOT),
    "coordinate_frame":"robot_base",
    "geometry_source":
        "RGB-D observations only",
    "semantic_source":
        "simulated semantic and instance masks",
    "ground_truth_geometry_used":False,
    "simulation_registry_read":False,
    "camera_views":
        len(camera_positions),
    "observed_points":len(points),
    "covered_points":
        int(covered.sum()),
    "uncovered_points":
        int((~covered).sum()),
    "model_counts":counts,
    "parameters":{
        "voxel_m":VOXEL,
        "geometry_padding_m":PADDING,
        "ransac_threshold_m":
            LINE_THRESHOLD,
        "branch_segment_length_m":
            BRANCH_SEGMENT_LENGTH,
        "leaf_voxel_m":LEAF_VOXEL,
        "unknown_voxel_m":UNKNOWN_VOXEL
    },
    "attachment_associations":
        attachment_summary,
    "stiffness_calibrated":False,
    "free_space_validated":False,
    "physical_contact_validated":False,
    "runtime_s":
        time.perf_counter()-START,
    **models
}

(OUT/"environment_model.json").write_text(
    json.dumps(report,indent=2)
)


# ==========================================
# 11. VISUALIZATION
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
    4:"#555555",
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
        color=color,
        alpha=0.18,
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

        ax.plot(
            *np.vstack([a,b]).T,
            color=color,
            linewidth=1.7
        )

for item in models["tomatoes"]:

    c = np.asarray(
        item["center_m"]
    )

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
        c[0],c[1],c[2]+d+0.020,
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
    "NTU LCL | V13 RGB-D Driven Reconstruction"
)

plt.tight_layout()

plt.savefig(
    OUT/"environment_model.png",
    dpi=180
)

plt.close(fig)


# ==========================================
# 12. FINAL RESULT
# ==========================================

print("\n===== V13 RGB-D MODEL RESULT =====")

for key,count in counts.items():

    print(key,":",count)

print("Total models:",sum(counts.values()))

print("Observed points:",len(points))

print("Uncovered points:",int((~covered).sum()))

print("Tomato targets:",len(models["tomatoes"]))

print("Ground truth geometry used: False")

print("Simulation registry read: False")

print("Physical stiffness calibrated: False")

print(
    "Modeling time:",
    round(time.perf_counter()-START,3),
    "s"
)

print("Output:",OUT)
