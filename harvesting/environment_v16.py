import numpy as np
from types import SimpleNamespace

from harvesting.environment_v13 import EnvironmentV13
from harvesting.environment import capsule_item
from harvesting.thin_geometry_v16 import fit_thin_capsule


class EnvironmentV16(EnvironmentV13):

    def __init__(self,root):

        super().__init__(root)

        with np.load(
            self.root/"semantic_map.npz"
        ) as data:

            self.points = data["points"].copy()
            self.labels = data["labels"].copy()
            self.ids = data["object_ids"].copy()

    def build(self,picked=(),active_cut=None):

        db = super().build(
            picked=picked,
            active_cut=active_cut
        )

        if active_cut is None:
            return db

        center = np.asarray(
            self.targets[active_cut]["center_m"]
        )

        replacements = {}

        for oid in np.unique(
            self.ids[self.labels==7]
        ):

            xyz = self.points[
                (self.labels==7)
                &(self.ids==oid)
            ]

            if np.linalg.norm(
                xyz-center,
                axis=1
            ).min()>0.120:
                continue

            fit = fit_thin_capsule(xyz)

            if fit is None:
                continue

            if (
                fit["angular_sectors"]<4
                or fit["rmse"]>0.002
            ):
                continue

            item = capsule_item(
                f"TENSION_V16_{oid}",
                "tension",
                fit["a"],
                fit["b"],
                fit["radius"]
            )

            item["object_id"] = int(oid)

            replacements[int(oid)] = item

            print(
                "Refined tension:",int(oid),
                "| Radius mm:",
                round(fit["radius"]*1000,3),
                "| RMSE mm:",
                round(fit["rmse"]*1000,3)
            )

        items = []

        for item in db.items:

            oid = item.get("object_id")

            if (
                oid in replacements
                and item["category"]=="tension"
            ):
                continue

            # Keep all fallback obstacles.
            # Do not discard unclassified points.

            items.append(item)

        items.extend(replacements.values())

        print(
            "Total collision models:",
            len(items)
        )

        return SimpleNamespace(
            items=items,
            lower=np.asarray([
                x["lower"] for x in items
            ]),
            upper=np.asarray([
                x["upper"] for x in items
            ])
        )
