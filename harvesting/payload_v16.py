import numpy as np

from harvesting.payload_v13 import PayloadBuilderV13
from harvesting.thin_geometry_v16 import fit_thin_capsule


class PayloadBuilderV16(PayloadBuilderV13):

    def __init__(self,environment):

        super().__init__(environment)

        with np.load(
            environment.root/"semantic_map.npz"
        ) as data:

            points = data["points"].copy()
            ids = data["object_ids"].copy()
            labels = data["labels"].copy()

        for tid,row in environment.harvest["targets"].items():

            if row["status"]!="INTERFACE_CANDIDATE":
                continue

            xyz = points[
                (ids==row["stem_object_id"])
                &(labels==8)
            ]

            fit = fit_thin_capsule(xyz)

            if fit is None:
                continue

            print(
                tid,
                "| Stem radius mm:",
                round(fit["radius"]*1000,3),
                "| RMSE mm:",
                round(fit["rmse"]*1000,3),
                "| Angular sectors:",
                fit["angular_sectors"]
            )

            if (
                fit["angular_sectors"]<4
                or fit["rmse"]>0.002
            ):
                continue

            for part in row["payload_parts"]:

                if part["name"]!="stem":
                    continue

                part["a_m"] = fit["a"].tolist()
                part["b_m"] = fit["b"].tolist()
                part["radius_m"] = fit["radius"]

                break
