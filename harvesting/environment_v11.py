import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scipy.optimize import linear_sum_assignment

from harvesting.environment import (
    capsule_item,
    sphere_item,
    box_item
)


class EnvironmentV11:

    def __init__(self, root):

        self.root = Path(root)

        self.data = json.loads(
            (
                self.root/"environment_v11"
                /"environment_model.json"
            ).read_text()
        )

        registry = json.loads(
            (
                self.root
                /"semantic_registry.json"
            ).read_text()
        )

        self.registry = {
            int(k):v
            for k,v in registry["objects"].items()
        }

        with np.load(
            self.root/"semantic_map.npz"
        ) as data:

            self.points = data["points"].copy()
            self.labels = data["labels"].copy()
            self.ids = data["object_ids"].copy()

        assert self.data["scene_version"]=="V11"

        self.targets = {
            x["id"]:x
            for x in self.data["tomatoes"]
        }

        self.interfaces = self.associate()

    def associate(self):

        targets = list(self.targets.values())

        attachments = self.data[
            "attachment_objects"
        ]

        stems = []
        calyxes = []

        for item in attachments:

            record = self.registry[
                item["object_id"]
            ]

            if record.get("subtype")=="fruit_stem":

                stems.append(item)

            elif "a_m" not in record:

                calyxes.append(item)

        def match(objects):

            assert len(objects)==len(targets), (
                len(objects),len(targets)
            )

            centers = np.asarray([
                x["center_m"] for x in objects
            ])

            fruits = np.asarray([
                x["center_m"] for x in targets
            ])

            D = np.linalg.norm(
                fruits[:,None,:]
                -centers[None,:,:],
                axis=2
            )

            rows,cols = linear_sum_assignment(D)

            result = {}

            for i,j in zip(rows,cols):

                assert D[i,j]<(
                    targets[i]["radius_m"]+0.04
                )

                result[targets[i]["id"]] = (
                    objects[j]
                )

            return result

        stem_map = match(stems)
        calyx_map = match(calyxes)

        result = {}

        for target_id,target in self.targets.items():

            stem = stem_map[target_id]
            calyx = calyx_map[target_id]

            record = self.registry[
                stem["object_id"]
            ]

            a = np.asarray(record["a_m"])
            b = np.asarray(record["b_m"])

            c = np.asarray(target["center_m"])

            if np.linalg.norm(a-c)>np.linalg.norm(b-c):
                cut = a
            else:
                cut = b

            candidates = []

            for branch in self.data[
                "semi_flexible_capsules"
            ]:

                aa = np.asarray(branch["a_m"])
                bb = np.asarray(branch["b_m"])

                d = min(
                    np.linalg.norm(aa-cut),
                    np.linalg.norm(bb-cut)
                )

                if d<=0.0001:

                    candidates.append(branch)

            assert len(candidates)==1, (
                target_id,
                "Ambiguous cut branch",
                [x["id"] for x in candidates]
            )

            result[target_id] = {
                "fruit_id":
                    target["scene_object_id"],
                "stem_id":stem["object_id"],
                "calyx_id":calyx["object_id"],
                "fixed_branch_id":
                    candidates[0]["id"],
                "cut_point_m":cut.tolist()
            }

        return result

    def build(
        self,
        picked=(),
        active_cut=None
    ):

        picked = set(picked)

        assert picked.issubset(self.targets)

        assert (
            active_cut is None
            or active_cut in picked
        )

        items = []

        removed_attachments = set()

        for target in picked:

            info = self.interfaces[target]

            removed_attachments.update([
                info["stem_id"],
                info["calyx_id"]
            ])

        for target_id,target in self.targets.items():

            if target_id in picked:
                continue

            items.append(
                sphere_item(
                    target_id,
                    "tomatoes",
                    np.asarray(target["center_m"]),
                    float(target["radius_m"])
                )
            )

        for key,category in [
            ("rigid_capsules","rigid"),
            ("semi_flexible_capsules","semi_flexible"),
            ("tension_segments","tension")
        ]:

            for row in self.data[key]:

                item_category = category

                if active_cut is not None:

                    cut_id = self.interfaces[
                        active_cut
                    ]["fixed_branch_id"]

                    if row["id"]==cut_id:

                        item_category = "cut_interface"

                item = capsule_item(
                    row["id"],
                    item_category,
                    np.asarray(row["a_m"]),
                    np.asarray(row["b_m"]),
                    float(row["radius_m"])
                )

                item["physical_radius_m"] = (
                    row["physical_radius_m"]
                )

                item["subtype"] = row.get(
                    "subtype","unknown"
                )

                item["stiffness_N_per_m"] = row.get(
                    "stiffness_N_per_m"
                )

                items.append(item)

        for key,category in [
            ("soft_regions","soft"),
            ("attachment_objects","attachment"),
            ("hard_boxes","hard"),
            ("unknown_boxes","unclassified")
        ]:

            for row in self.data[key]:

                if (
                    category=="attachment"
                    and row["object_id"]
                    in removed_attachments
                ):

                    continue

                c = np.asarray(row["center_m"])

                h = np.asarray(
                    row["half_extents_m"]
                )

                item = box_item(
                    row["id"],c-h,c+h
                )

                item["category"] = category

                item["stiffness_N_per_m"] = (
                    row.get("stiffness_N_per_m")
                )

                items.append(item)

        assert len({
            x["id"] for x in items
        })==len(items)

        return SimpleNamespace(
            items=items,
            lower=np.asarray([
                x["lower"] for x in items
            ]),
            upper=np.asarray([
                x["upper"] for x in items
            ])
        )
