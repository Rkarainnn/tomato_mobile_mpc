import json
from pathlib import Path

import numpy as np

from scipy.optimize import linear_sum_assignment


class CutInterfaceDetector:

    def __init__(
        self,
        target_manager,
        results_dir="results"
    ):

        self.manager = target_manager
        self.root = Path(results_dir)

        self.registry = json.loads(
            (
                self.root
                /"harvest_object_registry"
                /"registry.json"
            ).read_text()
        )

        self.geometry = json.loads(
            (
                self.root
                /"harvest_compact_model"
                /"scene_geometry.json"
            ).read_text()
        )

        self.rods = {
            int(k):v
            for k,v in self.geometry["rods"].items()
        }

        with np.load(
            self.root
            /"harvest_object_ownership"
            /"semantic_map_owned.npz"
        ) as data:

            mask = data["labels"] == 0

            self.points = data["points"][mask].copy()

            self.ids = data[
                "recovered_object_ids"
            ][mask].copy()

            self.owners = data[
                "movable_owner"
            ][mask].copy()

            self.voxel = float(data["voxel_size"])

        self.matches = self.match_targets()

    def match_targets(self):

        targets = list(
            self.manager.targets.values()
        )

        records = list(
            self.registry.items()
        )

        costs = np.full(
            (len(targets),len(records)),
            1e6
        )

        for i,target in enumerate(targets):

            for j,(key,record) in enumerate(records):

                stem_id = int(record["stem_id"])

                if stem_id not in self.rods:
                    continue

                stem = self.rods[stem_id]

                a = np.asarray(stem["a"])
                b = np.asarray(stem["b"])

                midpoint = (a+b)/2

                costs[i,j] = np.linalg.norm(
                    target.center-midpoint
                )

        rows,cols = linear_sum_assignment(costs)

        matches = {}

        for i,j in zip(rows,cols):

            target = targets[i]
            key,record = records[j]

            if costs[i,j] > target.radius+0.04:

                raise RuntimeError(
                    "Target association failed: "
                    +target.target_id
                )

            matches[target.target_id] = {
                "registry_key":key,
                "record":record,
                "association_distance_m":
                    float(costs[i,j])
            }

        if len(matches)!=len(targets):

            raise RuntimeError(
                "Incomplete target association"
            )

        return matches

    def find_fixed_branch(
        self,
        record,
        tolerance=0.0001
    ):

        cut = np.asarray(
            record["cut_point_m"],
            dtype=float
        )

        excluded = {
            int(record["fruit_id"]),
            int(record["calyx_id"]),
            int(record["stem_id"])
        }

        candidates = []

        for oid,rod in self.rods.items():

            if oid in excluded:
                continue

            a = np.asarray(rod["a"])
            b = np.asarray(rod["b"])

            endpoint_distance = min(
                np.linalg.norm(a-cut),
                np.linalg.norm(b-cut)
            )

            if endpoint_distance<=tolerance:

                candidates.append({
                    "id":oid,
                    "endpoint_error_m":
                        float(endpoint_distance),
                    "radius_m":
                        float(rod["radius"]),
                    "source":rod.get(
                        "source","unknown"
                    )
                })

        candidates.sort(
            key=lambda x:(
                x["endpoint_error_m"],
                x["id"]
            )
        )

        return cut,candidates

    def detect(
        self,
        target_id,
        raw_scans,
        interface_radius=0.005
    ):

        match = self.matches[target_id]

        record = match["record"]

        cut,branches = self.find_fixed_branch(
            record
        )

        if len(branches)!=1:

            return {
                "target":target_id,
                "status":"AMBIGUOUS_BRANCH",
                "branch_candidates":branches
            }

        branch_id = branches[0]["id"]

        allowed_ids = {
            int(record["stem_id"]),
            int(record["calyx_id"]),
            branch_id
        }

        distances = np.linalg.norm(
            self.points-cut,
            axis=1
        )

        indices = np.flatnonzero(
            (self.ids==-1)
            &
            (distances<=interface_radius)
        )

        keys = np.floor(
            self.points[indices]/self.voxel
        ).astype(np.int64)

        evidence = {
            int(i):set()
            for i in indices
        }

        for scan in raw_scans:

            with np.load(scan) as data:

                pts = data["points"]

                ids = data[
                    "object_ids"
                ].reshape(-1)

                labels = data[
                    "labels"
                ].reshape(-1)

                grid = np.floor(
                    pts/self.voxel
                ).astype(np.int64)

                for i,key in zip(indices,keys):

                    mask = (
                        (grid==key).all(axis=1)
                        &
                        (labels==0)
                    )

                    evidence[int(i)].update(
                        int(x) for x in ids[mask]
                    )

        verified = []
        unresolved = []

        for i in indices:

            i = int(i)

            observed = evidence[i]

            supported = bool(
                observed
                and observed.issubset(allowed_ids)
                and branch_id in observed
            )

            row = {
                "index":i,
                "xyz_m":
                    self.points[i].tolist(),
                "raw_ids":
                    sorted(observed),
                "distance_to_cut_mm":
                    float(distances[i]*1000)
            }

            if supported:
                verified.append(row)

            else:
                unresolved.append(row)

        return {
            "target":target_id,
            "status":"INTERFACE_DETECTED",
            "registry_key":
                match["registry_key"],
            "association_distance_mm":
                match["association_distance_m"]*1000,
            "fruit_id":int(record["fruit_id"]),
            "calyx_id":int(record["calyx_id"]),
            "stem_id":int(record["stem_id"]),
            "fixed_branch_id":branch_id,
            "cut_point_m":cut.tolist(),
            "branch_candidates":branches,
            "verified_mixed_voxels":verified,
            "unresolved_mixed_voxels":unresolved,
            "physical_contact_validated":False,
            "simulation_ground_truth_used":True
        }
