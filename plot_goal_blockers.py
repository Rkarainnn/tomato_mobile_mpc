import json
from pathlib import Path
from itertools import product

import numpy as np
import matplotlib.pyplot as plt
import nmpc_tcp_v4_fast as m
import local_geometry_refinement as ref

tcp, direction, fk, radii, meta = m.load_models()

def draw_box(ax, center, half, color):

    center = np.asarray(center)
    half = np.asarray(half)

    vertices = np.array([
        center + half*np.array(s)
        for s in product([-1,1],repeat=3)
    ])

    for i in range(8):
        for j in range(i+1,8):

            if bin(i^j).count("1") == 1:

                pts = vertices[[i,j]]
                ax.plot(*pts.T,color=color,lw=1.5)

def draw_sphere(ax,c,r,color,alpha):

    u,v = np.meshgrid(
        np.linspace(0,2*np.pi,24),
        np.linspace(0,np.pi,16)
    )

    ax.plot_surface(
        c[0]+r*np.cos(u)*np.sin(v),
        c[1]+r*np.sin(u)*np.sin(v),
        c[2]+r*np.cos(v),
        color=color,alpha=alpha,
        linewidth=0
    )

def draw_capsule(ax,a,b,r,color):

    d = b-a
    length = np.linalg.norm(d)

    if length < 1e-9:
        draw_sphere(ax,a,r,color,0.25)
        return

    d /= length

    v = np.array([1.,0,0])

    if abs(d@v)>0.9:
        v = np.array([0.,1,0])

    v -= d*(d@v)
    v /= np.linalg.norm(v)
    w = np.cross(d,v)

    theta,t = np.meshgrid(
        np.linspace(0,2*np.pi,24),
        np.linspace(0,length,12)
    )

    xyz = (
        a[:,None,None]
        +d[:,None,None]*t
        +r*v[:,None,None]*np.cos(theta)
        +r*w[:,None,None]*np.sin(theta)
    )

    ax.plot_surface(
        *xyz,color=color,
        alpha=0.25,linewidth=0
    )

    draw_sphere(ax,a,r,color,0.2)
    draw_sphere(ax,b,r,color,0.2)

    ax.plot(*np.vstack([a,b]).T,
            color=color,lw=2)

for target in ["T3","T4"]:

    source = (
        Path("results/goal_angle_refinement")
        /target/"comparison.json"
    )

    data = json.loads(source.read_text())

    rows = [
        r for r in data["rejected_candidates"]
        if r["stage"] == "environment"
    ]

    rows.sort(key=lambda r:(
        r["blocker_count"],
        r["max_deficit_mm"]
    ))

    best = rows[0]
    q = np.asarray(best["q_rad"])

    db,ti,center,radius,_,_ = (
        ref.create_environment(target)
    )

    A,B = fk(q)
    A = np.asarray(A)
    B = np.asarray(B)

    items = {x["id"]:x for x in db.items}

    fig = plt.figure(figsize=(16,6))

    for i,(elev,azim) in enumerate([
        (20,-90),
        (25,0),
        (85,-90)
    ],1):

        ax = fig.add_subplot(1,3,i,
                             projection="3d")

        draw_sphere(
            ax,center,radius,
            "red",0.65
        )

        for link in range(A.shape[1]):

            color = (
                "royalblue" if link==7
                else "gray"
            )

            draw_capsule(
                ax,A[:,link],B[:,link],
                float(radii[link]),color
            )

        for b in best["blockers"]:

            item = items[b["obstacle"]]

            v = np.asarray(
                item["parameters"]
            ).reshape(-1)

            if item["kind"]=="box":

                color = (
                    "orange"
                    if item["category"]=="unclassified"
                    else "green"
                )

                draw_box(
                    ax,v[:3],v[3:6],color
                )

                ax.text(
                    *v[:3],item["id"],
                    fontsize=6
                )

            elif item["kind"]=="rigid":

                draw_capsule(
                    ax,v[:3],v[3:6],
                    float(v[6]),"black"
                )

            elif item["kind"]=="tomato":

                draw_sphere(
                    ax,v[:3],float(v[3]),
                    "red",0.3
                )

        point = np.asarray(tcp(q)).reshape(3)

        ax.scatter(*point,c="cyan",s=50)

        ax.set_xlim(center[0]-.30,
                    center[0]+.15)

        ax.set_ylim(center[1]-.23,
                    center[1]+.23)

        ax.set_zlim(center[2]-.23,
                    center[2]+.23)

        ax.set_box_aspect([.45,.46,.46])

        ax.view_init(elev,azim)

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")

        ax.set_title(
            ["Front","Side","Top"][i-1]
        )

    fig.suptitle(
        f"{target} | Yaw {best['yaw_deg']} | "
        f"Elevation {best['elevation_deg']} | "
        f"Blockers {best['blocker_count']}"
    )

    output = Path("results/goal_blocker_plots")
    output.mkdir(parents=True,exist_ok=True)

    filename = output/f"{target}_blockers.png"

    fig.savefig(filename,dpi=200,
                bbox_inches="tight")

    plt.close(fig)

    print("\n=====",target,"=====")

    for b in best["blockers"]:
        print(
            b["capsule"],
            b["obstacle"],
            b["category"],
            "Distance:",
            round(b["distance_mm"],3),
            "mm"
        )

    print("Saved:",filename)
