import json
from types import SimpleNamespace

import numpy as np

from harvesting.environment_v11 import (
    EnvironmentV11
)

from harvesting.environment import box_item


class EnvironmentV12(EnvironmentV11):

    def __init__(self,root):

        super().__init__(root)

        diagnosis = json.loads(
            (
                self.root
                /"geometry_refinement"
                /"diagnosis.json"
            ).read_text()
        )

        self.known_boxes = []

        self.known_ids = set()

        for row in diagnosis["unknown_objects"]:

            oid = int(row["id"])

            shapes = row["shapes"]

            if len(shapes)!=1:
                continue

            shape = shapes[0]

            # PyBullet GEOM_BOX
            if shape["geometry_type"]!=3:
                continue

            if not np.allclose(
                row["orientation"],
                [0,0,0,1]
            ):
                continue

            c = (
                np.asarray(row["position_m"])
                +np.asarray(
                    shape["local_position"]
                )
            )

            half = np.asarray(
                shape["dimensions"]
            )/2

            xyz = self.points[
                (self.labels==0)
                &(self.ids==oid)
            ]

            if not len(xyz):
                continue

            # Include nominal shape
            # and all observed points.

            lo = np.minimum(
                c-half,
                xyz.min(axis=0)
            )-0.008

            hi = np.maximum(
                c+half,
                xyz.max(axis=0)
            )+0.008

            assert np.all(xyz>=lo)
            assert np.all(xyz<=hi)

            item = box_item(
                f"KNOWN_BOX_{oid}",
                lo,hi
            )

            item["category"] = "hard"

            self.known_boxes.append(item)

            self.known_ids.add(oid)

        unresolved_ids = set(
            map(
                int,
                np.unique(
                    self.ids[self.labels==0]
                )
            )
        )-self.known_ids

        # Do not discard unknown geometry
        # unless every unknown instance
        # was successfully reconstructed.

        self.replace_unknown = (
            len(unresolved_ids)==0
            and len(self.known_boxes)>0
        )

        print(
            "\n===== V12 BOX REFINEMENT ====="
        )

        print(
            "Verified objects:",
            len(self.known_boxes)
        )

        print(
            "Unresolved object IDs:",
            sorted(unresolved_ids)
        )

        print(
            "Replace unknown boxes:",
            self.replace_unknown
        )

    def build(
        self,
        picked=(),
        active_cut=None
    ):

        db = super().build(
            picked=picked,
            active_cut=active_cut
        )

        items = list(db.items)

        if self.replace_unknown:

            items = [
                item
                for item in items
                if item["category"]
                !="unclassified"
            ]

            items.extend(
                self.known_boxes
            )

        return SimpleNamespace(
            items=items,

            lower=np.asarray([
                item["lower"]
                for item in items
            ]),

            upper=np.asarray([
                item["upper"]
                for item in items
            ])
        )
