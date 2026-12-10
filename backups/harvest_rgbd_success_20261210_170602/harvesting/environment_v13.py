import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from harvesting.environment import (
    capsule_item,
    sphere_item,
    box_item
)


class EnvironmentV13:

    def __init__(self,root):

        self.root = Path(root)

        self.data = json.loads(
            (
                self.root/"environment_v13_rgbd"
                /"environment_model.json"
            ).read_text()
        )

        self.harvest = json.loads(
            (
                self.root/"harvest_v13_rgbd"
                /"harvest_model.json"
            ).read_text()
        )

        assert not self.data["ground_truth_geometry_used"]
        assert not self.harvest["ground_truth_geometry_used"]

        self.targets = {
            x["id"]:x
            for x in self.data["tomatoes"]
        }

    def build(
        self,
        picked=(),
        active_cut=None
    ):

        picked = set(picked)

        removed = set()

        cut_models = set()

        for tid in picked:

            row = self.harvest["targets"][tid]

            assert row["status"]=="INTERFACE_CANDIDATE"

            removed.update([
                row["fruit_object_id"],
                row["stem_object_id"],
                row["calyx_object_id"]
            ])

        if active_cut is not None:

            assert active_cut in picked


            info = self.harvest["targets"][active_cut]

            branch = info["selected_branch_candidate"]

            oid = branch["object_id"]

            cut = np.asarray(
                info["estimated_cut_point_m"],
                dtype=float
            )

            for row in self.data["semi_flexible_capsules"]:

                if row["object_id"] != oid:
                    continue

                a = np.asarray(row["a_m"])
                b = np.asarray(row["b_m"])

                ab = b-a

                t = np.clip(
                    (cut-a)@ab
                    /max(ab@ab,1e-12),
                    0,1
                )

                nearest = a+t*ab

                distance = np.linalg.norm(
                    cut-nearest
                )

                if distance <= row["radius_m"]+0.012:

                    cut_models.add(row["id"])

            assert cut_models, (
                active_cut,
                "Cut interface not resolved"
            )

            print(
                "Local cut segments:",
                active_cut,
                sorted(cut_models)
            )

        items = []

        for tid,row in self.targets.items():

            if tid in picked:
                continue

            items.append(
                sphere_item(
                    tid,
                    "tomatoes",
                    np.asarray(row["center_m"]),
                    float(row["radius_m"])
                )
            )

        for key,category in [
            ("rigid_capsules","rigid"),
            ("semi_flexible_capsules","semi_flexible"),
            ("tension_segments","tension"),
            ("soft_regions","soft"),
            ("attachment_objects","attachment"),
            ("hard_boxes","hard"),
            ("unknown_boxes","unclassified")
        ]:

            for row in self.data[key]:

                oid = row.get("object_id")

                if (
                    oid in removed
                    and category=="attachment"
                ):
                    continue

                cat = category

                if row["id"] in cut_models:
                    cat = "cut_interface"

                if row["kind"]=="rigid":

                    item = capsule_item(
                        row["id"],
                        cat,
                        np.asarray(row["a_m"]),
                        np.asarray(row["b_m"]),
                        float(row["radius_m"])
                    )

                else:

                    c = np.asarray(
                        row["center_m"]
                    )

                    h = np.asarray(
                        row["half_extents_m"]
                    )

                    item = box_item(
                        row["id"],
                        c-h,c+h
                    )

                    item["category"] = cat

                item["object_id"] = oid

                item["stiffness_N_per_m"] = (
                    row.get("stiffness_N_per_m")
                )

                items.append(item)

        return SimpleNamespace(
            items=items,
            lower=np.asarray([
                x["lower"] for x in items
            ]),
            upper=np.asarray([
                x["upper"] for x in items
            ])
        )
