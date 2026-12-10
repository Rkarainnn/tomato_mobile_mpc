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

        cut_model = None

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

            cut_model = self.harvest[
                "targets"
            ][active_cut][
                "selected_branch_candidate"
            ]["model_id"]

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

                if row["id"]==cut_model:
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
