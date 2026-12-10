import numpy as np

from types import SimpleNamespace

from harvesting.environment_v13 import EnvironmentV13
from harvesting.environment import box_item


class EnvironmentV15(EnvironmentV13):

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

        items = []

        refined = 0

        for item in db.items:

            lo = np.asarray(item["lower"])
            hi = np.asarray(item["upper"])

            distance = np.linalg.norm(
                np.maximum(
                    np.maximum(lo-center,center-hi),
                    0
                )
            )

            category = item["category"]

            # Refine observed fallback and leaf
            # geometry only. Preserve inferred rods,
            # rigid structures and cut interfaces.

            if (
                distance>0.120
                or category not in [
                    "soft","unclassified","semi_flexible","tension"
                ]
                or item.get("object_id") is None
            ):

                items.append(item)
                continue

            oid = item["object_id"]

            mask = (
                (self.ids==oid)
                &np.all(self.points>=lo,axis=1)
                &np.all(self.points<=hi,axis=1)
            )

            xyz = self.points[mask]
            labels = self.labels[mask]

            if not len(xyz):

                items.append(item)
                continue

            keys = np.column_stack([
                np.floor(
                    xyz/0.003
                ).astype(np.int64),
                labels
            ])

            _,inverse = np.unique(
                keys,
                axis=0,
                return_inverse=True
            )

            for i in np.unique(inverse):

                group = xyz[inverse==i]

                label = int(
                    labels[inverse==i][0]
                )

                lower = group.min(axis=0)-0.003
                upper = group.max(axis=0)+0.003

                part = box_item(
                    f'{item["id"]}_R{i}',
                    lower,upper
                )

                # Recover known semantic classes
                # without using scene geometry.

                part["category"] = {
                    2:"soft",
                    3:"rigid",
                    4:"hard",
                    6:"semi_flexible",
                    7:"tension",
                    8:"attachment"
                }.get(label,"unclassified")

                part["object_id"] = oid

                items.append(part)

            refined += 1

        print(
            "Locally refined regions:",
            refined,
            "| Total models:",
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
