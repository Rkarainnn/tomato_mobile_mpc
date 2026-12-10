import json
from pathlib import Path
from itertools import product

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import local_geometry_refinement as ref

ORIGINAL = ref.create_environment

FINE_VOXEL = 0.005
PADDING = 0.008

OUTPUT = Path(
    "results/collision_driven_refinement"
)

MAP = Path(
    "results/active_scan_v2/"
    "scan_20261209_170537/"
    "tomato_model_13_views/"
    "semantic_map.npz"
)

def load_points():

    with np.load(MAP) as data:

        print("NPZ fields:",data.files)

        xyz = None
        labels = None

        for key in [
            "points","xyz","points_m",
            "xyz_m","positions","voxel_points"
        ]:
            if key in data:
                value = np.asarray(data[key])
                if value.ndim==2 and value.shape[1]==3:
                    xyz = value
                    break

        if xyz is None:
            raise RuntimeError(
                "Point field not identified"
            )

        for key in [
            "labels","label","semantic_labels",
            "semantic","class_ids","classes"
        ]:
            if key in data:
                value = np.asarray(
                    data[key]
                ).reshape(-1)

                if len(value)==len(xyz):
                    labels = value
                    break

        if labels is None:
            raise RuntimeError(
                "Semantic label field not identified"
            )

        points = xyz[labels==0]

        assert len(points)>0
        assert np.isfinite(points).all()

        return points


def get_blocker_ids(target):

    path = (
        Path("results/goal_angle_refinement")
        /target/"comparison.json"
    )

    data = json.loads(path.read_text())

    rows = [
        r for r in data["rejected_candidates"]
        if r["stage"]=="environment"
    ]

    rows.sort(key=lambda r:(
        r["blocker_count"],
        r["max_deficit_mm"]
    ))

    selected = []
    ids = set()

    for row in rows:

        q = np.asarray(row["q_rad"])

        if any(
            np.linalg.norm(q-old)<0.05
            for old in selected
        ):
            continue

        selected.append(q)

        for b in row["blockers"]:

            if b["category"]=="unclassified":
                ids.add(b["obstacle"])

        if len(selected)>=8:
            break

    return ids


def draw_box(ax,lo,hi,color,lw=1):

    vertices = np.array([
        [hi[j] if s[j] else lo[j]
         for j in range(3)]
        for s in product([0,1],repeat=3)
    ])

    for i in range(8):
        for j in range(i+1,8):

            if bin(i^j).count("1")==1:
                ax.plot(
                    *vertices[[i,j]].T,
                    color=color,lw=lw
                )


def plot_refinement(
    target,records
):

    if not records:
        return

    n = len(records)

    fig = plt.figure(
        figsize=(12,4*n)
    )

    for i,record in enumerate(records):

        points,lo,hi,children,oid = record

        for j,(el,az) in enumerate([
            (20,-90),(25,0),(80,-90)
        ]):

            ax = fig.add_subplot(
                n,3,i*3+j+1,
                projection="3d"
            )

            ax.scatter(
                *points.T,
                s=5,c="black"
            )

            draw_box(
                ax,lo,hi,"orange",2
            )

            for child in children:

                draw_box(
                    ax,
                    child["lower"],
                    child["upper"],
                    "royalblue",0.8
                )

            ax.set_xlim(lo[0]-.003,hi[0]+.003)
            ax.set_ylim(lo[1]-.003,hi[1]+.003)
            ax.set_zlim(lo[2]-.003,hi[2]+.003)

            ax.set_box_aspect(
                np.maximum(hi-lo,.001)
            )

            ax.view_init(el,az)

            ax.set_title(
                oid+" | "+str(len(points))+" pts"
            )

    fig.tight_layout()

    filename = (
        OUTPUT/target/
        "point_cloud_refinement.png"
    )

    fig.savefig(filename,dpi=150)
    plt.close(fig)

    print("Saved plot:",filename)


def create_environment(target):

    db,ti,center,radius,goal,desired = (
        ORIGINAL(target)
    )

    points = load_points()
    ids = get_blocker_ids(target)

    print("\n===== COLLISION-DRIVEN REFINEMENT =====")
    print("Target:",target)
    print("Selected obstacles:",sorted(ids))

    old_items = list(db.items)

    new_items = []
    records = []
    report = []
    matched_ids = set()

    for item in old_items:

        oid = item["id"]

        if (
            oid not in ids
            or item["category"]!="unclassified"
            or item["kind"]!="box"
        ):
            new_items.append(item)
            continue

        matched_ids.add(oid)

        lo = np.asarray(item["lower"])
        hi = np.asarray(item["upper"])

        mask = (
            (points>=lo-1e-9).all(axis=1)
            &
            (points<=hi+1e-9).all(axis=1)
        )

        pts = points[mask]

        if not len(pts):

            print(oid,"No points: KEEP")

            new_items.append(item)
            continue

        grid = np.floor(
            (pts-lo)/FINE_VOXEL
        ).astype(int)

        _,inverse = np.unique(
            grid,axis=0,
            return_inverse=True
        )

        covered = np.zeros(
            len(pts),dtype=bool
        )

        children = []

        for k in np.unique(inverse):

            group = pts[inverse==k]

            low = np.maximum(
                lo,group.min(axis=0)-PADDING
            )

            high = np.minimum(
                hi,group.max(axis=0)+PADDING
            )

            c = (low+high)/2
            h = (high-low)/2

            child = dict(item)

            child["id"] = (
                oid+f"_C{k:04d}"
            )

            child["parameters"] = (
                np.r_[c,h].reshape(
                    np.asarray(
                        item["parameters"]
                    ).shape
                )
            )

            child["lower"] = low
            child["upper"] = high

            children.append(child)

            covered |= (
                (pts>=low-1e-9).all(axis=1)
                &
                (pts<=high+1e-9).all(axis=1)
            )

        assert covered.all(),oid

        new_items.extend(children)

        records.append(
            (pts,lo,hi,children,oid)
        )

        report.append({
            "obstacle":oid,
            "points":len(pts),
            "children":len(children),
            "coverage_passed":True
        })

        print(
            oid,
            "| Points:",len(pts),
            "| New boxes:",len(children),
            "| Coverage: PASS"
        )

    assert len(matched_ids)>0,(
        "No selected obstacle IDs matched"
    )

    assert len(report)>0,(
        "No selected obstacles refined"
    )

    db.items = new_items

    db.lower = np.asarray([
        x["lower"] for x in new_items
    ])

    db.upper = np.asarray([
        x["upper"] for x in new_items
    ])

    ti = next(
        i for i,x in enumerate(db.items)
        if x["category"]=="tomatoes"
        and x["id"]==target
    )

    assert len(set(
        x["id"] for x in db.items
    ))==len(db.items)

    db.parameters([ti])

    out = OUTPUT/target
    out.mkdir(parents=True,exist_ok=True)

    summary = {
        "target":target,
        "old_obstacles":len(old_items),
        "new_obstacles":len(new_items),
        "refined_obstacles":len(report),
        "voxel_m":FINE_VOXEL,
        "padding_m":PADDING,
        "observed_point_coverage_passed":True,
        "free_space_validated":False,
        "unmatched_ids":sorted(ids-matched_ids),
        "details":report
    }

    (out/"refinement.json").write_text(
        json.dumps(summary,indent=2)
    )

    plot_refinement(
        target,records[:8]
    )

    print("\nOld obstacles:",len(old_items))
    print("New obstacles:",len(new_items))
    print("Refined blockers:",len(report))

    return db,ti,center,radius,goal,desired


if __name__=="__main__":

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target",
        choices=["T3","T4"],
        required=True
    )

    args = parser.parse_args()

    create_environment(args.target)
