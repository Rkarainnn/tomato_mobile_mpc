from pathlib import Path

import numpy as np
import casadi as ca

from harvesting.payload import (
    PayloadPart,
    CompoundPayload
)


class PayloadBuilderV13:

    def __init__(self,environment):

        self.env = environment

        root = Path(
            "results/tool_kinematics_v2"
        )

        self.fp = ca.Function.load(
            str(root/"flange_position.casadi")
        )

        self.fr = ca.Function.load(
            str(root/"flange_rotation.casadi")
        )

        self.fk = ca.Function.load(
            str(root/"capsule_fk_9.casadi")
        )

    def build(self,target_id,q):

        data = self.env.harvest[
            "targets"
        ][target_id]

        assert data["status"]=="INTERFACE_CANDIDATE"

        q = np.asarray(q,float).reshape(6)

        pos = np.asarray(
            self.fp(q)
        ).reshape(3)

        rot = np.asarray(
            self.fr(q)
        ).reshape(3,3)

        parts = []

        for row in data["payload_parts"]:

            a = np.asarray(row["a_m"])
            b = np.asarray(row["b_m"])

            parts.append(
                PayloadPart(
                    name=row["name"],
                    a_local=rot.T@(a-pos),
                    b_local=rot.T@(b-pos),
                    radius=float(row["radius_m"])
                )
            )

        return CompoundPayload(
            target_id=target_id,
            parts=parts,
            pick_q=q.copy()
        )
