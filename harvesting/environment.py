import json
from pathlib import Path
from collections import Counter

import numpy as np

import symbolic_collision as sc

from nmpc_rigid_v4 import EnvironmentDatabase

from harvesting.config import CONFIG


def segment_distance(points,a,b):

    ab = b-a

    t = np.clip(
        (points-a)@ab /
        max(ab@ab,1e-12),
        0,1
    )

    return np.linalg.norm(
        points-a-t[:,None]*ab,
        axis=1
    )


def capsule_item(name,category,a,b,r):

    return {
        "id":name,
        "category":category,
        "kind":"rigid",
        "parameters":np.r_[a,b,r],
        "lower":np.minimum(a,b)-r,
        "upper":np.maximum(a,b)+r
    }


def sphere_item(name,category,c,r):

    return {
        "id":name,
        "category":category,
        "kind":"tomato",
        "parameters":np.r_[c,r],
        "lower":c-r,
        "upper":c+r
    }


def box_item(name,lo,hi):

    return {
        "id":name,
        "category":"unclassified",
        "kind":"box",
        "parameters":np.r_[
            (lo+hi)/2,
            (hi-lo)/2
        ],
        "lower":lo,
        "upper":hi
    }


class HarvestEnvironment:

    def __init__(
        self,
        manager,
        detector,
        results_dir="results"
    ):

        self.manager = manager
        self.detector = detector

        self.root = Path(results_dir)

        self.points = detector.points
        self.ids = detector.ids
        self.rods = detector.rods

        self.padding = CONFIG.geometry_padding

        data = json.loads(
            (
                self.root
                /"general_harvest"
                /"cut_interfaces.json"
            ).read_text()
        )

        self.interfaces = data["targets"]

        self.picked = set()

        self.placed_objects = []

        self.database = None

    def build(
        self,
        picked_targets=(),
        active_cut=None,
        basket_contents=()
    ):

        picked = set(picked_targets)

        if not picked.issubset(
            self.manager.targets
        ):

            raise ValueError(
                "Unknown picked target"
            )

        if (
            active_cut is not None
            and active_cut not in picked
        ):

            raise ValueError(
                "Active cut target must be picked"
            )

        env = sc.load_environment()

        db = EnvironmentDatabase(env)

        original_count = len(db.items)

        removed_ids = set()

        fixed_branches = {}

        mixed_points = {}

        centers = []

        for target_id in sorted(picked):

            interface = self.interfaces[
                target_id
            ]

            if (
                interface["status"]
                !="INTERFACE_DETECTED"
            ):

                raise RuntimeError(
                    "Unverified interface: "
                    +target_id
                )

            for key in [
                "fruit_id",
                "calyx_id",
                "stem_id"
            ]:

                removed_ids.add(
                    int(interface[key])
                )

            branch_id = int(
                interface["fixed_branch_id"]
            )

            fixed_branches[branch_id] = (
                target_id
            )

            centers.append(
                self.manager.targets[
                    target_id
                ].center
            )

            for row in interface[
                "verified_mixed_voxels"
            ]:

                index = int(row["index"])

                assert self.ids[index] == -1

                mixed_points[index] = target_id

        retained = ~np.isin(
            self.ids,list(removed_ids)
        )

        represented = np.zeros(
            len(self.points),
            dtype=bool
        )

        local = np.zeros(
            len(self.points),
            dtype=bool
        )

        for center in centers:

            local |= (
                np.linalg.norm(
                    self.points-center,
                    axis=1
                )<=CONFIG.local_radius
            )

        # Keep known geometry, except picked
        # tomatoes and old unclassified boxes.

        items = []

        removed_tomatoes = 0

        for item in db.items:

            category = item["category"]

            if (
                category=="tomatoes"
                and item["id"] in picked
            ):

                removed_tomatoes += 1
                continue

            if (
                category=="unclassified"
                and item["kind"]=="box"
            ):

                continue

            items.append(item)

        assert removed_tomatoes==len(picked)

        # Replace local known rods using
        # their registered geometric models.

        selected_rods = set(
            fixed_branches
        )

        for oid in np.unique(
            self.ids[local & retained]
        ):

            oid = int(oid)

            if oid in self.rods:

                selected_rods.add(oid)

        selected_rods -= removed_ids

        rod_count = 0

        for oid in sorted(selected_rods):

            rod = self.rods[oid]

            a = np.asarray(rod["a"])
            b = np.asarray(rod["b"])

            mask = (
                (self.ids==oid)
                & retained
            )

            pts = self.points[mask]

            radius = float(
                rod["radius"]
            )

            if len(pts):

                radius = max(
                    radius,
                    float(
                        segment_distance(
                            pts,a,b
                        ).max()
                    )
                )

            radius += self.padding

            owner = fixed_branches.get(oid)

            is_active_cut = (
                active_cut is not None
                and owner==active_cut
            )

            category = (
                "cut_interface"
                if is_active_cut
                else "unclassified"
            )

            name = (
                "CUT_BRANCH_"+owner
                if owner is not None
                else f"LOCAL_ROD_{oid}"
            )

            items.append(
                capsule_item(
                    name,category,
                    a,b,radius
                )
            )

            if len(pts):

                assert np.all(
                    segment_distance(
                        pts,a,b
                    )<=radius+1e-9
                )

            represented[mask] = True

            rod_count += 1

        # Preserve verified mixed voxels.
        # Only the currently active cut
        # receives the special interface tag.

        for index,target_id in (
            mixed_points.items()
        ):

            assert retained[index]

            c = self.points[index]

            category = (
                "cut_interface"
                if target_id==active_cut
                else "unclassified"
            )

            items.append(
                sphere_item(
                    "CUT_MIXED_"
                    +target_id
                    +"_"+str(index),
                    category,
                    c,self.padding
                )
            )

            represented[index] = True

        # Rebuild remaining unknown points.
        # Each point belongs to one voxel.

        remaining = (
            retained & ~represented
        )

        voxel_counts = {}

        for level,mask,voxel in [
            (
                "FINE",
                remaining & local,
                CONFIG.fine_voxel
            ),
            (
                "COARSE",
                remaining & ~local,
                0.040
            )
        ]:

            indices = np.flatnonzero(mask)

            if not len(indices):

                voxel_counts[level] = 0
                continue

            pts = self.points[indices]

            keys = np.floor(
                pts/voxel
            ).astype(np.int64)

            unique,inverse = np.unique(
                keys,
                axis=0,
                return_inverse=True
            )

            order = np.argsort(
                inverse,
                kind="stable"
            )

            splits = np.flatnonzero(
                np.diff(inverse[order])
            )+1

            groups = np.split(
                order,splits
            )

            for k,group in enumerate(groups):

                selected = indices[group]

                xyz = self.points[selected]

                lo = (
                    xyz.min(axis=0)
                    -self.padding
                )

                hi = (
                    xyz.max(axis=0)
                    +self.padding
                )

                assert np.all(
                    xyz>=lo-1e-9
                )

                assert np.all(
                    xyz<=hi+1e-9
                )

                items.append(
                    box_item(
                        f"UC_{level}_{k:05d}",
                        lo,hi
                    )
                )

                represented[selected] = True

            voxel_counts[level] = len(groups)

        # Restore already placed objects
        # as static basket obstacles.

        placed_count = 0

        for content in basket_contents:

            for part in content["parts"]:

                a = np.asarray(part["a_m"])
                b = np.asarray(part["b_m"])

                radius = float(
                    part["radius_m"]
                )

                items.append(
                    capsule_item(
                        "PLACED_"
                        +content["target"]
                        +"_"+part["name"],
                        "placed_fruit",
                        a,b,radius
                    )
                )

                placed_count += 1

        # Every retained observation must
        # have a corresponding representation.

        uncovered = (
            retained & ~represented
        )

        assert not uncovered.any(), (
            "Uncovered retained observations: "
            +str(int(uncovered.sum()))
        )

        assert len({
            item["id"] for item in items
        })==len(items)

        db.items = items

        db.lower = np.asarray([
            item["lower"]
            for item in items
        ])

        db.upper = np.asarray([
            item["upper"]
            for item in items
        ])

        self.database = db

        self.picked = picked

        self.placed_objects = list(
            basket_contents
        )

        counts = Counter(
            item["category"]
            for item in items
        )

        report = {
            "picked_targets":sorted(picked),
            "active_cut":active_cut,
            "original_obstacles":
                original_count,
            "updated_obstacles":
                len(items),
            "removed_tomatoes":
                removed_tomatoes,
            "removed_unknown_points":
                int((~retained).sum()),
            "retained_unknown_points":
                int(retained.sum()),
            "rod_capsules":
                rod_count,
            "mixed_voxel_spheres":
                len(mixed_points),
            "fine_boxes":
                voxel_counts.get("FINE",0),
            "coarse_boxes":
                voxel_counts.get("COARSE",0),
            "placed_payload_capsules":
                placed_count,
            "uncovered_points":
                int(uncovered.sum()),
            "point_coverage_passed":True,
            "categories":dict(counts),
            "free_space_validated":False,
            "physical_contact_validated":False
        }

        return db,report
