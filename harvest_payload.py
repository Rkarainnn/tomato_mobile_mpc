import numpy as np
import pybullet as p

class HarvestPayload:

    def __init__(self, radius):

        self.radius = float(radius)
        self.body = None
        self.robot = None
        self.flange = None
        self.relative_pos = None
        self.relative_orn = None

        assert self.radius > 0

    def attach(self, robot, flange, fruit_center):

        if self.body is not None:
            raise RuntimeError("Payload already attached")

        self.robot = robot
        self.flange = flange

        state = p.getLinkState(
            robot, flange,
            computeForwardKinematics=True
        )

        inv_p, inv_q = p.invertTransform(
            state[4], state[5]
        )

        self.relative_pos, self.relative_orn = (
            p.multiplyTransforms(
                inv_p, inv_q,
                list(fruit_center),
                [0,0,0,1]
            )
        )

        col = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=self.radius
        )

        vis = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=self.radius,
            rgbaColor=[0.85,0.04,0.03,1]
        )

        self.body = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=list(fruit_center)
        )

        self.update()

        print("Payload attached")
        print("Radius (mm):", self.radius*1000)
        print("Local center:", self.relative_pos)

    def world_geometry(self):

        if self.body is None:
            raise RuntimeError("No payload")

        state = p.getLinkState(
            self.robot,
            self.flange,
            computeForwardKinematics=True
        )

        pos, orn = p.multiplyTransforms(
            state[4],
            state[5],
            self.relative_pos,
            self.relative_orn
        )

        return np.asarray(pos), self.radius, orn

    def update(self):

        if self.body is None:
            return

        pos, radius, orn = self.world_geometry()

        p.resetBasePositionAndOrientation(
            self.body,
            pos.tolist(),
            orn
        )

    def check_obstacles(self, obstacles, margin=0.02):

        self.update()

        violations = []

        for obstacle in obstacles:

            if obstacle == self.body:
                continue

            contacts = p.getClosestPoints(
                self.body,
                obstacle,
                distance=margin
            )

            for contact in contacts:

                if contact[8] < margin:

                    violations.append({
                        "obstacle": int(obstacle),
                        "distance_m": float(contact[8])
                    })

        return violations

    def remove(self):

        if self.body is not None:

            p.removeBody(self.body)
            self.body = None

        print("Payload removed")
