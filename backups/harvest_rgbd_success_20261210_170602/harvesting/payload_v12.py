import numpy as np

from harvesting.payload_v11 import (
    PayloadBuilderV11
)

from harvesting.payload import (
    PayloadPart,
    CompoundPayload
)


def segment_distance(points,a,b):

    points = np.asarray(points,float)
    a = np.asarray(a,float)
    b = np.asarray(b,float)

    ab = b-a

    t = np.clip(
        (points-a)@ab
        /max(ab@ab,1e-12),
        0,1
    )

    nearest = a+t[:,None]*ab

    return np.linalg.norm(
        points-nearest,
        axis=1
    )


class PayloadBuilderV12(PayloadBuilderV11):

    def build(self,target_id,q):

        target = self.env.targets[target_id]

        info = self.env.interfaces[target_id]

        q = np.asarray(q,float).reshape(6)

        pos = np.asarray(
            self.fp(q)
        ).reshape(3)

        rot = np.asarray(
            self.fr(q)
        ).reshape(3,3)

        center = np.asarray(
            target["center_m"]
        )

        physical_radius = float(
            target["physical_radius_m"]
        )

        collision_radius = float(
            target["radius_m"]
        )

        parts = []
        geometry = []

        def add(name,a,b,r):

            a = np.asarray(a,float)
            b = np.asarray(b,float)
            r = float(r)

            parts.append(
                PayloadPart(
                    name=name,
                    a_local=rot.T@(a-pos),
                    b_local=rot.T@(b-pos),
                    radius=r
                )
            )

            geometry.append(
                (name,a,b,r)
            )

        # ---------------------------------
        # 1. Fruit
        # ---------------------------------

        fruit_points = self.env.points[
            self.env.ids==info["fruit_id"]
        ]

        radius = max(
            collision_radius,
            1.035*physical_radius
        )

        if len(fruit_points):

            radius = max(
                radius,
                np.linalg.norm(
                    fruit_points-center,
                    axis=1
                ).max()
            )

        add(
            "fruit",
            center,center,radius
        )

        # ---------------------------------
        # 2. Short fruit stem
        # ---------------------------------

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
                segment_distance(
                    stem_points,a,b
                ).max()
            )

        add(
            "stem",
            a,b,
            stem_radius+0.003
        )

        # ---------------------------------
        # 3. Calyx geometry prior
        # ---------------------------------

        # Reconstruct the same six calyx
        # lobes defined by the V11 scene.

        top = center+np.array([
            0,0,0.85*physical_radius
        ])

        for i in range(6):

            angle = 2*np.pi*i/6

            d = np.array([
                np.cos(angle),
                np.sin(angle),
                0
            ])

            s = np.array([
                -np.sin(angle),
                np.cos(angle),
                0
            ])

            vertices = np.array([
                top,

                top
                +d*physical_radius*0.35
                +s*physical_radius*0.12,

                top
                +d*physical_radius*0.88
                +np.array([0,0,-0.007]),

                top
                +d*physical_radius*0.35
                -s*physical_radius*0.12
            ])

            tip = vertices[2]

            rr = float(
                segment_distance(
                    vertices,top,tip
                ).max()
            )+0.001

            add(
                f"calyx_{i}",
                top,tip,rr
            )

        # ---------------------------------
        # 4. Observation-driven refinement
        # ---------------------------------

        calyx_points = self.env.points[
            self.env.ids==info["calyx_id"]
        ]

        assert len(calyx_points)>0

        covered = np.zeros(
            len(calyx_points),
            dtype=bool
        )

        for name,a,b,r in geometry:

            covered |= (
                segment_distance(
                    calyx_points,a,b
                )<=r+1e-9
            )

        missing = calyx_points[~covered]

        # Use local occupied spheres
        # instead of globally inflating
        # entire calyx lobes.

        voxel_size = 0.003

        if len(missing):

            voxels = np.floor(
                missing/voxel_size
            ).astype(np.int64)

            _,inverse = np.unique(
                voxels,
                axis=0,
                return_inverse=True
            )

            for i in np.unique(inverse):

                xyz = missing[inverse==i]

                c = xyz.mean(axis=0)

                r = float(
                    np.linalg.norm(
                        xyz-c,axis=1
                    ).max()
                )+0.003

                add(
                    f"calyx_extra_{i}",
                    c,c,r
                )

        # ---------------------------------
        # 5. Verify point coverage
        # ---------------------------------

        checks = [
            ("fruit",fruit_points),
            ("stem",stem_points),
            ("calyx",calyx_points)
        ]

        for category,xyz in checks:

            if not len(xyz):
                continue

            valid = np.zeros(
                len(xyz),dtype=bool
            )

            for name,a,b,r in geometry:

                valid |= (
                    segment_distance(
                        xyz,a,b
                    )<=r+1e-9
                )

            assert valid.all(), (
                target_id,
                category,
                int((~valid).sum())
            )

        print(
            target_id,
            "| Payload parts:",len(parts),
            "| Calyx residual points:",
            len(missing)
        )

        return CompoundPayload(
            target_id=target_id,
            parts=parts,
            pick_q=q.copy()
        )
