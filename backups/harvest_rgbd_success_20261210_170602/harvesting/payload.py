import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import casadi as ca

from harvesting.config import CONFIG


def point_segment_distance(points,a,b):

    points = np.asarray(points).reshape(-1,3)

    ab = b-a

    t = np.clip(
        (points-a)@ab /
        max(ab@ab,1e-12),
        0,1
    )

    return np.linalg.norm(
        points-a-t[:,None]*ab,
        axis=1
    )


@dataclass
class PayloadPart:

    name: str
    a_local: np.ndarray
    b_local: np.ndarray
    radius: float

    def world(self,pos,rot):

        return (
            self.name,
            pos+rot@self.a_local,
            pos+rot@self.b_local,
            self.radius
        )

    def to_dict(self):

        return {
            "name":self.name,
            "a_local_m":self.a_local.tolist(),
            "b_local_m":self.b_local.tolist(),
            "radius_m":float(self.radius)
        }


@dataclass
class CompoundPayload:

    target_id: str
    parts: list
    pick_q: np.ndarray

    def world_parts(self,q,fp,fr):

        pos = np.asarray(fp(q)).reshape(3)
        rot = np.asarray(fr(q)).reshape(3,3)

        return [
            part.world(pos,rot)
            for part in self.parts
        ]

    def symbolic_parts(self,q,fp,fr):

        pos = fp(q)
        rot = fr(q)

        return [
            (
                part.name,
                pos+rot@ca.DM(part.a_local),
                pos+rot@ca.DM(part.b_local),
                float(part.radius)
            )
            for part in self.parts
        ]

    def to_dict(self):

        return {
            "target":self.target_id,
            "pick_q_rad":self.pick_q.tolist(),
            "payload_capsules":len(self.parts),
            "parts":[
                part.to_dict()
                for part in self.parts
            ]
        }


class PayloadBuilder:

    def __init__(
        self,
        manager,
        detector,
        results_dir="results"
    ):

        self.manager = manager
        self.detector = detector

        self.root = Path(results_dir)

        model_dir = (
            self.root/"tool_kinematics_v2"
        )

        self.fp = ca.Function.load(
            str(model_dir/"flange_position.casadi")
        )

        self.fr = ca.Function.load(
            str(model_dir/"flange_rotation.casadi")
        )

        self.fk = ca.Function.load(
            str(model_dir/"capsule_fk_9.casadi")
        )

        self.reference = json.loads(
            (
                self.root
                /"harvest_payload"
                /"validation.json"
            ).read_text()
        )

        self.geometry = json.loads(
            (
                self.root
                /"harvest_compound_payload"
                /"validation.json"
            ).read_text()
        )

    def reference_pick_q(self,target_id):

        return np.asarray(
            self.reference[target_id]["pick_q_rad"],
            dtype=float
        ).reshape(6)

    def build(self,target_id,pick_q):

        if target_id not in self.manager.targets:

            raise ValueError(target_id)

        pick_q = np.asarray(
            pick_q,dtype=float
        ).reshape(6)

        old_q = self.reference_pick_q(
            target_id
        )

        old_pos = np.asarray(
            self.fp(old_q)
        ).reshape(3)

        old_rot = np.asarray(
            self.fr(old_q)
        ).reshape(3,3)

        new_pos = np.asarray(
            self.fp(pick_q)
        ).reshape(3)

        new_rot = np.asarray(
            self.fr(pick_q)
        ).reshape(3,3)

        source = self.geometry[target_id]

        parts = []

        # Recover the original world geometry,
        # then transform it into the new flange frame.

        for item in source["parts"]:

            name = item["name"]

            if name.startswith("observed_"):
                continue

            a_old = np.asarray(
                item["a_local_m"]
            )

            b_old = np.asarray(
                item["b_local_m"]
            )

            a_world = (
                old_pos+old_rot@a_old
            )

            b_world = (
                old_pos+old_rot@b_old
            )

            a_local = (
                new_rot.T@(a_world-new_pos)
            )

            b_local = (
                new_rot.T@(b_world-new_pos)
            )

            parts.append(
                PayloadPart(
                    name=name,
                    a_local=a_local,
                    b_local=b_local,
                    radius=float(item["radius_m"])
                )
            )

        assert parts

        # Use registered ownership rather than
        # hard-coded target numbers or point indices.

        record = self.detector.matches[
            target_id
        ]["record"]

        calyx_id = int(record["calyx_id"])
        stem_id = int(record["stem_id"])

        mask = np.isin(
            self.detector.ids,
            [calyx_id,stem_id]
        )

        points = self.detector.points[mask]
        ids = self.detector.ids[mask]

        local_points = (
            points-new_pos
        )@new_rot

        inflation_count = 0

        for xyz,oid in zip(local_points,ids):

            if oid==calyx_id:

                candidates = [
                    part for part in parts
                    if part.name.startswith("calyx")
                ]

            else:

                candidates = [
                    part for part in parts
                    if part.name=="stem"
                ]

            assert candidates

            distances = [
                float(
                    point_segment_distance(
                        xyz,
                        part.a_local,
                        part.b_local
                    )[0]
                )
                for part in candidates
            ]

            clearances = [
                d-part.radius
                for d,part in zip(
                    distances,candidates
                )
            ]

            if min(clearances)<=0:
                continue

            j = int(np.argmin(clearances))

            selected = candidates[j]

            selected.radius = max(
                selected.radius,
                distances[j]+CONFIG.payload_padding
            )

            inflation_count += 1

        # Validate coverage of all movable
        # calyx and stem observations.

        covered = np.zeros(
            len(local_points),
            dtype=bool
        )

        for part in parts:

            distance = point_segment_distance(
                local_points,
                part.a_local,
                part.b_local
            )

            if part.name.startswith("calyx"):

                component = ids==calyx_id

            elif part.name=="stem":

                component = ids==stem_id

            else:
                continue

            covered |= (
                component
                & (distance<=part.radius+1e-9)
            )

        assert covered.all(), (
            "Uncovered movable points: "
            +str(int((~covered).sum()))
        )

        payload = CompoundPayload(
            target_id=target_id,
            parts=parts,
            pick_q=pick_q.copy()
        )

        report = payload.to_dict()

        report.update({
            "movable_points":len(points),
            "covered_movable_points":
                int(covered.sum()),
            "uncovered_movable_points":
                int((~covered).sum()),
            "inflation_count":inflation_count,
            "point_coverage_passed":True,
            "total_collision_capsules":
                9+len(parts),
            "simulation_ground_truth_used":True,
            "collision_validated":False
        })

        return payload,report
