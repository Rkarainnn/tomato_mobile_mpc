import json
from pathlib import Path

import numpy as np
import pybullet as p
import tm5_greenhouse_scene as scene

REGISTRY = {}

original_tomato = scene.tomato


def body_ids():

    return {
        p.getBodyUniqueId(i)
        for i in range(p.getNumBodies())
    }


def registered_tomato(
    center, radius, name, case
):

    before = body_ids()

    mesh_ids = []
    rod_ids = []

    original_mesh = scene.mesh
    original_rod = scene.rod

    def tracked_mesh(*args,**kwargs):

        body = original_mesh(
            *args,**kwargs
        )

        mesh_ids.append(body)

        return body

    def tracked_rod(*args,**kwargs):

        body = original_rod(
            *args,**kwargs
        )

        rod_ids.append(body)

        return body

    scene.mesh = tracked_mesh
    scene.rod = tracked_rod

    try:

        stem_tip = original_tomato(
            center,radius,name,case
        )

    finally:

        scene.mesh = original_mesh
        scene.rod = original_rod

    created = body_ids()-before

    assert len(mesh_ids)==2
    assert len(rod_ids)==1

    fruit,calyx = mesh_ids
    stem = rod_ids[0]

    assert created == {
        fruit,calyx,stem
    }

    assert scene.TARGETS[-1]["id"]==fruit

    REGISTRY[name] = {
        "fruit_id":fruit,
        "calyx_id":calyx,
        "stem_id":stem,
        "movable_ids":[fruit,calyx,stem],
        "center_m":list(center),
        "radius_m":float(radius),
        "cut_point_m":
            np.asarray(stem_tip).tolist()
    }

    return stem_tip


def build_scene():

    REGISTRY.clear()

    old = scene.tomato

    scene.tomato = registered_tomato

    try:

        scene.scene()

    finally:

        scene.tomato = old

    assert len(REGISTRY)==4

    return REGISTRY


if __name__=="__main__":

    p.connect(p.DIRECT)

    try:

        registry = build_scene()

        output = Path(
            "results/harvest_object_registry"
        )

        output.mkdir(
            parents=True,exist_ok=True
        )

        (output/"registry.json").write_text(
            json.dumps(registry,indent=2)
        )

        print("\n===== OBJECT REGISTRY =====")

        for name,row in registry.items():

            print(
                name,
                "| Fruit:",row["fruit_id"],
                "| Calyx:",row["calyx_id"],
                "| Stem:",row["stem_id"]
            )

        print("Registry: PASS")

    finally:

        p.disconnect()
