import numpy as np
import casadi as ca

from harvesting.config import CONFIG


T = np.linspace(0,1,33)[:,None]


def capsule_distance(a,b,r,item):

    v = np.asarray(
        item["parameters"]
    ).reshape(-1)

    samples = a+T*(b-a)

    if item["kind"]=="rigid":

        oa = v[:3]
        ob = v[3:6]

        ab = ob-oa

        t = np.clip(
            (samples-oa)@ab /
            max(ab@ab,1e-12),
            0,1
        )

        delta = (
            samples-oa-t[:,None]*ab
        )

        d = np.linalg.norm(
            delta,axis=1
        )-v[6]

    elif item["kind"]=="tomato":

        d = np.linalg.norm(
            samples-v[:3],axis=1
        )-v[3]

    elif item["kind"]=="box":

        delta = np.maximum(
            np.abs(samples-v[:3])-v[3:6],
            0
        )

        d = np.linalg.norm(
            delta,axis=1
        )

    else:

        raise ValueError(item["kind"])

    return float(
        d.min()-r
        -np.linalg.norm(b-a)/64
    )


class GeneralCollision:

    def __init__(
        self,
        database,
        builder,
        radii,
        lower,
        upper,
        payload=None,
        actual_validator=None
    ):

        self.items = database.items

        self.lo = np.asarray([
            item["lower"]
            for item in self.items
        ])

        self.hi = np.asarray([
            item["upper"]
            for item in self.items
        ])

        self.builder = builder

        self.radii = np.asarray(
            radii
        ).reshape(9)

        self.lower = np.asarray(
            lower
        ).reshape(6)

        self.upper = np.asarray(
            upper
        ).reshape(6)

        self.payload = payload

        self.actual_validator = (
            actual_validator
        )

        self.interface_indices = [
            i for i,item in enumerate(self.items)
            if item["category"]=="cut_interface"
        ]

    def parts(self,q):

        A,B = self.builder.fk(q)

        A = np.asarray(A).T
        B = np.asarray(B).T

        parts = [
            (
                f"robot_{i}",
                A[i],B[i],
                float(self.radii[i])
            )
            for i in range(9)
        ]

        if self.payload is not None:

            parts.extend(
                self.payload.world_parts(
                    q,
                    self.builder.fp,
                    self.builder.fr
                )
            )

        return parts

    def symbolic_parts(self,q):

        A,B = self.builder.fk(q)

        parts = [
            (
                f"robot_{i}",
                A[:,i],B[:,i],
                float(self.radii[i])
            )
            for i in range(9)
        ]

        if self.payload is not None:

            parts.extend(
                self.payload.symbolic_parts(
                    q,
                    self.builder.fp,
                    self.builder.fr
                )
            )

        return parts

    def cut_values(self,q):

        result = {}

        for name,a,b,r in self.parts(q)[9:]:

            for i in self.interface_indices:

                item = self.items[i]

                key = name+":"+item["id"]

                result[key] = capsule_distance(
                    a,b,r,item
                )

        return result

    def evaluate(self,q):

        q = np.asarray(
            q,dtype=float
        ).reshape(6)

        bad = {}
        cut = {}

        if not np.isfinite(q).all():

            return {"nonfinite_state":0.0},cut

        if (
            np.any(q<self.lower-1e-9)
            or np.any(q>self.upper+1e-9)
        ):

            return {"joint_limit":0.0},cut

        parts = self.parts(q)

        for j,(name,a,b,r) in enumerate(parts):

            lo = np.minimum(a,b)-r
            hi = np.maximum(a,b)+r

            broad = np.linalg.norm(
                np.maximum(
                    np.maximum(
                        self.lo-hi,
                        lo-self.hi
                    ),0
                ),axis=1
            )

            candidates = set(
                np.flatnonzero(
                    broad<=CONFIG.hard_margin
                    +np.linalg.norm(b-a)/64
                    +0.001
                ).tolist()
            )

            if j>=9:

                candidates.update(
                    self.interface_indices
                )

            for i in sorted(candidates):

                item = self.items[i]

                d = capsule_distance(
                    a,b,r,item
                )

                key = name+":"+item["id"]

                if (
                    j>=9
                    and item["category"]
                    =="cut_interface"
                ):

                    cut[key] = d

                elif d<CONFIG.hard_margin-1e-6:

                    bad[key] = d

        # Payload versus robot.
        # The tool is the virtual attachment interface.

        for name,a,b,r in parts[9:]:

            for j,arm in enumerate(parts[:9]):

                if j==7:
                    continue

                arm_name,aa,bb,rr = arm

                item = {
                    "kind":"rigid",
                    "parameters":np.r_[aa,bb,rr]
                }

                d = capsule_distance(
                    a,b,r,item
                )

                if d<CONFIG.self_margin-1e-6:

                    bad[
                        name+":"+arm_name
                    ] = d

        if self.actual_validator is not None:

            self.actual_validator.set_q(q)

            valid,reason = (
                self.actual_validator
                .actual_geometry_valid()
            )

            if not valid:

                bad[
                    "actual:"+str(reason)
                ] = 0.0

        return bad,cut

    def state_valid(self,q):

        bad,cut = self.evaluate(q)

        return (
            not bad
            and all(
                d>=CONFIG.hard_margin-1e-6
                for d in cut.values()
            )
        )

    def edge_valid(
        self,qa,qb,resolution=None
    ):

        if resolution is None:
            resolution = CONFIG.validation_step

        delta = qb-qa

        n = max(
            1,int(np.ceil(
                np.max(np.abs(delta))
                /resolution
            ))
        )

        for s in np.linspace(0,1,n+1):

            if not self.state_valid(
                qa+s*delta
            ):

                return False

        return True
