import numpy as np

from harvesting.collision import (
    GeneralCollision,
    capsule_distance
)


class SemanticCollision(GeneralCollision):

    def __init__(
        self,
        *args,
        initial_q,
        strategy="HYBRID",
        **kwargs
    ):

        self.escape_pairs = {}
        self.strategy = strategy

        super().__init__(*args,**kwargs)

        self.item_by_id = {
            x["id"]:x
            for x in self.database.items
        } if hasattr(self,"database") else {
            x["id"]:x
            for x in args[0].items
        }

        bad,_ = super().evaluate(initial_q)

        payload_names = {
            part.name
            for part in self.payload.parts
        }

        for pair,d in bad.items():

            name,oid = pair.split(":",1)

            if name not in payload_names:
                continue

            item = self.item_by_id.get(oid)

            if item is None:
                continue

            category = item["category"]

            # Unknown and rigid geometry
            # must remain hard constraints.

            if category not in [
                "semi_flexible",
                "soft",
                "tension"
            ]:
                continue

            minimum = 0.0

            if (
                category=="soft"
                and strategy in [
                    "FLEXIBLE","HYBRID"
                ]
            ):

                minimum = -0.030

            elif (
                category=="semi_flexible"
                and strategy=="HYBRID"
            ):

                minimum = -0.012

            # Never permit negative clearance
            # against the tension segments.

            if d < minimum:
                continue

            self.escape_pairs[pair] = {
                "part":name,
                "item":item,
                "initial_clearance":float(d),
                "minimum_clearance":minimum
            }

        print(
            "Strategy:",strategy,
            "| Initial separation pairs:",
            len(self.escape_pairs)
        )

    def escape_distances(self,q):

        if not self.escape_pairs:
            return {}

        world = {
            name:(a,b,r)
            for name,a,b,r in
            self.payload.world_parts(
                q,
                self.builder.fp,
                self.builder.fr
            )
        }

        result = {}

        for pair,row in self.escape_pairs.items():

            a,b,r = world[row["part"]]

            result[pair] = float(
                capsule_distance(
                    a,b,r,row["item"]
                )
            )

        return result

    def cut_values(self,q):

        result = super().cut_values(q)

        result.update(
            self.escape_distances(q)
        )

        return result

    def evaluate(self,q):

        bad,cut = super().evaluate(q)

        distances = self.escape_distances(q)

        for pair,d in distances.items():

            minimum = self.escape_pairs[
                pair
            ]["minimum_clearance"]

            if d>=minimum-1e-8:

                bad.pop(pair,None)

            else:

                bad[pair] = d

            cut[pair] = d

        return bad,cut
