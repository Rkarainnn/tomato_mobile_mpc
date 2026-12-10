import os
import numpy as np

from types import SimpleNamespace

from harvesting.environment_v16 import EnvironmentV16
from harvesting.payload_v16 import PayloadBuilderV16
from harvesting.environment import capsule_item


ALPHA = float(
    os.environ.get("CUT_ALPHA","0.6")
)

assert 0.0 < ALPHA <= 1.0


class AdaptiveEnvironmentV17(EnvironmentV16):

    def __init__(self,root):

        super().__init__(root)

        self.remaining_stems = {}

        self.fallback_labels = {
            x["id"]:x.get("semantic_label",0)
            for x in self.data["unknown_boxes"]
        }

    def build(self,picked=(),active_cut=None):

        db = super().build(
            picked=picked,
            active_cut=active_cut
        )

        items = []

        recovered = 0

        for item in db.items:

            item = dict(item)

            # Preserve original fallback geometry.
            # Recover its observed semantic category.

            if item["category"]=="unclassified":

                label = self.fallback_labels.get(
                    item["id"],0
                )

                category = {
                    2:"soft",
                    6:"semi_flexible",
                    7:"tension"
                }.get(label)

                if category is not None:

                    item["category"] = category

                    recovered += 1

            # Original upper branch remains fixed
            # when a shorter stem is harvested.

            if (
                ALPHA<1.0
                and item["category"]=="cut_interface"
            ):

                item["category"] = "semi_flexible"

            items.append(item)

        # Preserve the upper stem after cutting.

        for tid in picked:

            if tid not in self.remaining_stems:
                continue

            row = self.remaining_stems[tid]

            category = (
                "cut_interface"
                if tid==active_cut
                else "semi_flexible"
            )

            item = capsule_item(
                f"REMAINING_STEM_{tid}",
                category,
                row["a"],
                row["b"],
                row["radius"]
            )

            items.append(item)

        print(
            "Recovered semantic fallback:",
            recovered
        )

        print(
            "Cut alpha:",ALPHA,
            "| Models:",len(items)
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


class AdaptivePayloadV17(PayloadBuilderV16):

    def __init__(self,environment):

        super().__init__(environment)

        if ALPHA>=1.0:
            return

        for tid,row in environment.harvest[
            "targets"
        ].items():

            if row["status"]!="INTERFACE_CANDIDATE":
                continue

            center = np.asarray(
                row["fruit_center_m"]
            )

            for part in row["payload_parts"]:

                if part["name"]!="stem":
                    continue

                a = np.asarray(
                    part["a_m"],float
                )

                b = np.asarray(
                    part["b_m"],float
                )

                if (
                    np.linalg.norm(a-center)
                    >
                    np.linalg.norm(b-center)
                ):

                    a,b = b,a

                cut = a+ALPHA*(b-a)

                radius = float(
                    part["radius_m"]
                )

                environment.remaining_stems[tid] = {
                    "a":cut.copy(),
                    "b":b.copy(),
                    "radius":radius
                }

                part["a_m"] = a.tolist()
                part["b_m"] = cut.tolist()

                row["estimated_cut_point_m"] = (
                    cut.tolist()
                )

                row["adaptive_cut_alpha"] = ALPHA

                print(
                    tid,
                    "| Adaptive cut:",
                    ALPHA,
                    "| Retained stem mm:",
                    round(
                        np.linalg.norm(cut-a)*1000,
                        3
                    ),
                    "| Fixed stem mm:",
                    round(
                        np.linalg.norm(b-cut)*1000,
                        3
                    )
                )

                break
