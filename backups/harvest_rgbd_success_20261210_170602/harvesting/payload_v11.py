from pathlib import Path
from types import SimpleNamespace

import numpy as np
import casadi as ca

from harvesting.payload import (
    PayloadPart,
    CompoundPayload,
    point_segment_distance
)


class PayloadBuilderV11:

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

        target = self.env.targets[target_id]
        info = self.env.interfaces[target_id]

        q = np.asarray(q).reshape(6)

        pos = np.asarray(self.fp(q)).reshape(3)
        rot = np.asarray(self.fr(q)).reshape(3,3)

        center = np.asarray(target["center_m"])

        radius = float(target["radius_m"])

        parts = []

        def add(name,a,b,r):

            parts.append(
                PayloadPart(
                    name=name,
                    a_local=rot.T@(a-pos),
                    b_local=rot.T@(b-pos),
                    radius=float(r)
                )
            )

        add(
            "fruit",
            center,center,radius
        )

        stem = self.env.registry[
            info["stem_id"]
        ]

        a = np.asarray(stem["a_m"])
        b = np.asarray(stem["b_m"])

        stem_points = self.env.points[
            self.env.ids==info["stem_id"]
        ]

        stem_radius = float(
            stem["radius_m"]
        )

        if len(stem_points):

            stem_radius = max(
                stem_radius,
                float(
                    point_segment_distance(
                        stem_points,a,b
                    ).max()
                )
            )

        add(
            "stem",a,b,
            stem_radius+0.003
        )

        if np.linalg.norm(a-center)<np.linalg.norm(b-center):

            base = a

        else:

            base = b

        calyx = self.env.points[
            self.env.ids==info["calyx_id"]
        ]

        assert len(calyx)>0

        angles = np.arctan2(
            calyx[:,1]-base[1],
            calyx[:,0]-base[0]
        )

        sectors = np.floor(
            (angles+np.pi)/(2*np.pi)*6
        ).astype(int)%6

        for i in range(6):

            xyz = calyx[sectors==i]

            if not len(xyz):
                continue

            distances = np.linalg.norm(
                xyz-base,axis=1
            )

            tip = xyz[
                np.argmax(distances)
            ]

            rr = float(
                point_segment_distance(
                    xyz,base,tip
                ).max()
            )+0.003

            add(
                f"calyx_{i}",
                base,tip,rr
            )

        payload = CompoundPayload(
            target_id=target_id,
            parts=parts,
            pick_q=q.copy()
        )

        # Verify coverage of observed components.

        world = payload.world_parts(
            q,self.fp,self.fr
        )

        covered = np.zeros(
            len(calyx),dtype=bool
        )

        for name,aa,bb,rr in world:

            if name.startswith("calyx"):

                covered |= (
                    point_segment_distance(
                        calyx,aa,bb
                    )<=rr+1e-9
                )

        assert covered.all()

        return payload
