import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nmpc_tcp_v4_fast as m

ROOT = Path("results")

MAP = ROOT / (
    "active_scan_v2/scan_20261209_170537/"
    "tomato_model_13_views/semantic_map.npz"
)

output = ROOT/"fruit_association"
output.mkdir(parents=True,exist_ok=True)

with np.load(MAP) as data:

    xyz = None
    labels = None

    for key in [
        "points","xyz","points_m",
        "xyz_m","positions","voxel_points"
    ]:

        if key in data:

            arr = np.asarray(data[key])

            if arr.ndim==2 and arr.shape[1]==3:
                xyz = arr
                break

    assert xyz is not None, data.files

    for key in [
        "labels","label","semantic_labels",
        "semantic","class_ids","classes"
    ]:

        if key in data:

            arr = np.asarray(data[key]).reshape(-1)

            if len(arr)==len(xyz):
                labels = arr
                break

    assert labels is not None, data.files

assert np.isfinite(xyz).all()

unknown = xyz[labels==0]
tomatoes = xyz[labels==1]
leaves = xyz[labels==2]
metal = xyz[labels==3]

assert len(unknown)>0
assert len(tomatoes)>0

leaf_tree = cKDTree(leaves) if len(leaves) else None
metal_tree = cKDTree(metal) if len(metal) else None

results = {}

for target in ["T1","T2","T3","T4"]:

    db,ti,c,r,*_ = m.create_environment(target)

    c = np.asarray(c).reshape(3)
    r = float(r)

    distance = np.linalg.norm(
        unknown-c,axis=1
    )

    # Analyze the fruit and nearby 30 mm shell.
    mask = distance <= r+0.030

    pts = unknown[mask]

    radial = distance[mask]-r

    fruit_points = tomatoes[
        np.linalg.norm(
            tomatoes-c,axis=1
        ) <= r+0.005
    ]

    assert len(fruit_points)>0,target

    tree = cKDTree(fruit_points)

    nearest,_ = tree.query(pts)

    leaf_dist = (
        leaf_tree.query(pts)[0]
        if leaf_tree is not None
        else np.full(len(pts),np.inf)
    )

    metal_dist = (
        metal_tree.query(pts)[0]
        if metal_tree is not None
        else np.full(len(pts),np.inf)
    )

    # Candidate association only.
    # No points are deleted or reclassified.
    probable = (
        (np.abs(radial)<=0.008)
        & (nearest<=0.008)
        & (leaf_dist>nearest+0.003)
        & (metal_dist>nearest+0.003)
    )

    inside = radial<0

    ambiguous = inside & ~probable

    report = {
        "radius_mm":r*1000,
        "nearby_unknown_points":int(len(pts)),
        "inside_fruit_sphere":int(inside.sum()),
        "association_candidates":int(probable.sum()),
        "inside_association_candidates":
            int((inside & probable).sum()),
        "inside_ambiguous_points":
            int(ambiguous.sum()),
        "association_validated":False,
        "points_removed":0
    }

    results[target] = report

    np.savez(
        output/f"{target}_association.npz",
        points=pts,
        radial_distance_m=radial,
        nearest_tomato_m=nearest,
        nearest_leaf_m=leaf_dist,
        nearest_metal_m=metal_dist,
        candidate_mask=probable
    )

    fig = plt.figure(figsize=(15,9))

    for i,(elev,azim) in enumerate([
        (20,-90),
        (20,0),
        (85,-90)
    ],1):

        ax = fig.add_subplot(
            2,3,i,projection="3d"
        )

        ax.scatter(
            *fruit_points.T,
            c="red",s=5,
            alpha=.5,
            label="Tomato"
        )

        ax.scatter(
            *pts[~probable].T,
            c="gray",s=5,
            label="Unknown"
        )

        ax.scatter(
            *pts[probable].T,
            c="royalblue",s=7,
            label="Candidate association"
        )

        ax.set_xlim(c[0]-.07,c[0]+.07)
        ax.set_ylim(c[1]-.07,c[1]+.07)
        ax.set_zlim(c[2]-.07,c[2]+.07)

        ax.set_box_aspect([1,1,1])
        ax.view_init(elev,azim)

        ax.set_title(
            ["Front","Side","Top"][i-1]
        )

        if i==1:
            ax.legend(fontsize=7)

    ax = fig.add_subplot(2,1,2)

    ax.hist(
        radial*1000,
        bins=50,
        color="gray",
        alpha=.5,
        label="All nearby unknown points"
    )

    ax.hist(
        radial[probable]*1000,
        bins=30,
        color="royalblue",
        alpha=.7,
        label="Association candidates"
    )

    ax.axvline(
        0,color="red",
        linestyle="--"
    )

    ax.set_xlabel(
        "Signed distance to fruit sphere (mm)"
    )

    ax.set_ylabel("Point count")
    ax.legend()

    fig.suptitle(
        target+" - Fruit Association Diagnosis"
    )

    fig.tight_layout()

    fig.savefig(
        output/f"{target}_association.png",
        dpi=180
    )

    plt.close(fig)

(output/"summary.json").write_text(
    json.dumps(results,indent=2)
)

print("\n===== FINAL FRUIT ASSOCIATION =====")

for target,row in results.items():

    print("\n",target)

    for key,value in row.items():
        print(key,":",value)

print("\nSaved:",output)
