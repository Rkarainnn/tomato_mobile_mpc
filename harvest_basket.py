import numpy as np
import pybullet as p

BASKET_SIZE = np.array([0.25, 0.25, 0.12])
WALL = 0.005

class HarvestBasket:

    def __init__(self, center, top_z):

        self.center = np.asarray(center, dtype=float)
        self.top_z = float(top_z)

        self.bottom_z = self.top_z - BASKET_SIZE[2]

        self.ids = []
        self.local_positions = []
        self.half_extents = []

        self.color = [0.65, 0.43, 0.20, 1.0]

        self.build()

    def add_box(self, half, position):

        half = np.asarray(half, dtype=float)
        position = np.asarray(position, dtype=float)

        col = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half.tolist()
        )

        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half.tolist(),
            rgbaColor=self.color
        )

        body = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=position.tolist()
        )

        self.ids.append(body)
        self.local_positions.append(position)
        self.half_extents.append(half)

    def build(self):

        x, y = self.center[:2]
        L, W, H = BASKET_SIZE

        z = self.bottom_z + H/2

        # Bottom
        self.add_box(
            [L/2, W/2, WALL/2],
            [x, y, self.bottom_z+WALL/2]
        )

        # Left and right walls
        for sign in [-1, 1]:

            self.add_box(
                [L/2, WALL/2, H/2],
                [x, y+sign*(W/2-WALL/2), z]
            )

        # Front and rear walls
        for sign in [-1, 1]:

            self.add_box(
                [WALL/2, W/2-WALL, H/2],
                [x+sign*(L/2-WALL/2), y, z]
            )

    def update_base(self, position, orientation):

        for body, local in zip(
            self.ids, self.local_positions
        ):

            world_pos, world_orn = p.multiplyTransforms(
                position,
                orientation,
                local.tolist(),
                [0,0,0,1]
            )

            p.resetBasePositionAndOrientation(
                body, world_pos, world_orn
            )

    def remove(self):

        for body in self.ids:
            p.removeBody(body)

        self.ids.clear()


class VirtualHarvest:

    def __init__(self):

        self.body = None
        self.constraint = None
        self.collected = []

    def attach(self, robot, flange, fruit):

        if self.body is not None:
            raise RuntimeError("Already carrying a fruit")

        state = p.getLinkState(
            robot, flange,
            computeForwardKinematics=True
        )

        flange_pos = state[4]
        flange_orn = state[5]

        fruit_pos, fruit_orn = (
            p.getBasePositionAndOrientation(fruit)
        )

        inv_pos, inv_orn = p.invertTransform(
            flange_pos, flange_orn
        )

        relative_pos, relative_orn = (
            p.multiplyTransforms(
                inv_pos, inv_orn,
                fruit_pos, fruit_orn
            )
        )

        self.body = fruit
        self.robot = robot
        self.flange = flange

        self.relative_pos = relative_pos
        self.relative_orn = relative_orn

        print("Virtual harvest: ATTACHED")

    def update(self):

        if self.body is None:
            return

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

        p.resetBasePositionAndOrientation(
            self.body, pos, orn
        )

    def release(self):

        if self.body is None:
            raise RuntimeError("No fruit attached")

        body = self.body

        self.collected.append(body)
        self.body = None

        print("Virtual harvest: RELEASED")
        print("Collected:", len(self.collected))

        return body
