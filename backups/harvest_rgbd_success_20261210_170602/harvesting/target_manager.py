from dataclasses import dataclass
from enum import Enum
import numpy as np

import symbolic_collision as sc

from nmpc_rigid_v4 import EnvironmentDatabase


class TargetStatus(str, Enum):

    PENDING = "PENDING"
    ACTIVE = "ACTIVE"
    ATTACHED = "ATTACHED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class Target:

    target_id: str
    center: np.ndarray
    radius: float

    status: TargetStatus = (
        TargetStatus.PENDING
    )

    attempts: int = 0
    failure_reason: str = ""

    def to_dict(self):

        return {
            "target_id": self.target_id,
            "center_m": self.center.tolist(),
            "radius_m": float(self.radius),
            "status": self.status.value,
            "attempts": int(self.attempts),
            "failure_reason": self.failure_reason
        }


class TargetManager:

    def __init__(self, database):

        self.targets = {}

        for item in database.items:

            if item["category"] != "tomatoes":
                continue

            params = np.asarray(
                item["parameters"],
                dtype=float
            ).reshape(-1)

            if len(params) != 4:

                raise ValueError(
                    "Unexpected tomato parameters: "
                    +str(params)
                )

            center = params[:3].copy()
            radius = float(params[3])

            target_id = str(item["id"])

            if target_id in self.targets:
                raise ValueError(
                    "Duplicate target: "+target_id
                )

            if (
                not np.isfinite(params).all()
                or radius <= 0
            ):
                raise ValueError(
                    "Invalid target: "+target_id
                )

            self.targets[target_id] = Target(
                target_id=target_id,
                center=center,
                radius=radius
            )

        if not self.targets:
            raise RuntimeError(
                "No tomatoes detected"
            )

    @classmethod
    def from_environment(cls):

        environment = sc.load_environment()

        database = EnvironmentDatabase(
            environment
        )

        return cls(database)

    def pending(self):

        return [
            t for t in self.targets.values()
            if t.status == TargetStatus.PENDING
        ]

    def has_remaining_targets(self):

        return bool(self.pending())

    def select_next_target(
        self,
        current_tcp=None
    ):

        candidates = self.pending()

        if not candidates:
            return None

        if current_tcp is None:

            return sorted(
                candidates,
                key=lambda t:t.target_id
            )[0]

        current_tcp = np.asarray(
            current_tcp,
            dtype=float
        ).reshape(3)

        # Initial ordering heuristic:
        # prefer the nearest pending fruit.

        return min(
            candidates,
            key=lambda t:(
                np.linalg.norm(
                    t.center-current_tcp
                ),
                t.target_id
            )
        )

    def activate(self,target_id):

        target = self.targets[target_id]

        if target.status != TargetStatus.PENDING:
            raise RuntimeError(
                "Target is not pending"
            )

        target.status = TargetStatus.ACTIVE
        target.attempts += 1

    def attach(self,target_id):

        target = self.targets[target_id]

        if target.status != TargetStatus.ACTIVE:
            raise RuntimeError(
                "Target is not active"
            )

        target.status = TargetStatus.ATTACHED

    def complete(self,target_id):

        target = self.targets[target_id]

        if target.status != TargetStatus.ATTACHED:
            raise RuntimeError(
                "Target is not attached"
            )

        target.status = TargetStatus.COMPLETED

    def fail(self,target_id,reason):

        target = self.targets[target_id]

        if target.status == TargetStatus.COMPLETED:
            raise RuntimeError(
                "Target already completed"
            )

        target.status = TargetStatus.FAILED
        target.failure_reason = str(reason)

    def summary(self):

        return {
            "total_targets":len(self.targets),
            "targets":[
                t.to_dict()
                for t in self.targets.values()
            ],
            "counts":{
                status.value:sum(
                    t.status==status
                    for t in self.targets.values()
                )
                for status in TargetStatus
            }
        }
