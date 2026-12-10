import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybullet as p
import matplotlib.pyplot as plt

from PIL import Image
from scipy.spatial.transform import Rotation

import tm5_greenhouse_scene_v11 as env
import semantic_camera_v11 as sc
import nmpc_baseline as baseline


OLD = Path(
    "results/active_scan_v2/"
    "scan_20261209_170537"
)

OUT = (
    Path("results/active_scan_v11")
    /time.strftime("scan_%Y%m%d_%H%M%S")
)

VOXEL = 0.003

parser = argparse.ArgumentParser()

parser.add_argument(
    "--gui",action="store_true"
)

args = parser.parse_args()

OUT.mkdir(parents=True,exist_ok=False)


def unit(v):

    return v/max(
        np.linalg.norm(v),1e-12
    )


def extrinsic(camera):

    f = unit(
        np.asarray(camera.forward_local)
    )

    u = unit(
        np.asarray(camera.up_local)
    )

    r = unit(np.cross(f,u))

    u = unit(np.cross(r,f))

    T = np.eye(4)

    T[:3,:3] = np.column_stack([
        r,-u,f
    ])

    T[:3,3] = camera.offset

    return T


p.connect(
    p.GUI if args.gui else p.DIRECT,
    options=(
        "--background_color_red=0.90 "
        "--background_color_green=0.92 "
        "--background_color_blue=0.94"
    )
)

records = []
clouds = []
camera_positions = []

try:

    env.scene()

    robot,joints,flange = env.load_robot()

    env.register_robot(robot)

    (
        _,names,lower,upper,vel,links
    ) = baseline.get_robot_info(robot)

    for link in range(
        -1,p.getNumJoints(robot)
    ):

        p.changeVisualShape(
            robot,link,
            rgbaColor=[
                0.76,0.78,0.81,1
            ]
        )

    camera = sc.EyeInHandCamera(
        robot,flange
    )

    T_fc = extrinsic(camera)

    validator = baseline.CollisionValidator(
        robot,
        joints,
        links,
        lower,
        upper,
        env.HARD_IDS[0]
    )

    q = np.array([
        p.getJointState(robot,j)[0]
        for j in joints
    ])

    home = q.copy()

    def set_q(q):

        baseline.set_q(
            robot,joints,q
        )

    def state_valid(q):

        if (
            np.any(q<lower)
            or np.any(q>upper)
        ):

            return False

        set_q(q)

        valid,reason = (
            validator.check_current()
        )

        if not valid:
            return False

        for body in env.HARD_IDS:

            if body==env.HARD_IDS[0]:
                continue

            if p.getClosestPoints(
                robot,body,
                distance=0.003
            ):

                return False

        return True

    def edge_valid(qa,qb):

        n = max(
            1,int(np.ceil(
                np.max(np.abs(qb-qa))
                /np.deg2rad(0.5)
            ))
        )

        for t in np.linspace(
            0,1,n+1
        ):

            if not state_valid(
                qa+t*(qb-qa)
            ):

                set_q(qa)

                return False

        set_q(qa)

        return True

    def move(qa,qb):

        n = max(
            2,int(np.ceil(
                np.max(np.abs(qb-qa))
                /np.deg2rad(1)
            ))
        )

        for t in np.linspace(0,1,n):

            set_q(
                qa+t*(qb-qa)
            )

            if args.gui:

                time.sleep(0.015)

    if args.gui:

        p.configureDebugVisualizer(
            p.COV_ENABLE_GUI,0
        )

        env.setup_camera(
            SimpleNamespace(
                yaw=-145,
                pitch=-15,
                distance=1.60
            )
        )

    scene_report = env.export_registry()

    assert len(env.TARGETS)>0

    assert len(
        env.SEMI_FLEXIBLE_SEGMENTS
    )>0

    assert state_valid(home), (
        "Initial pose is not valid"
    )

    (OUT/"semantic_registry.json").write_text(
        json.dumps(scene_report,indent=2)
    )

    print("\n===== V11 ACTIVE SCAN =====")
    print("Output:",OUT)

    for i in range(13):

        filename = OLD/f"S{i}"/"scan.npz"

        assert filename.exists(), filename

        with np.load(filename) as old:

            view = old["view_matrix"]

        T_wc_gl = np.linalg.inv(
            view.reshape(4,4)
        )

        # Convert OpenGL camera frame
        # into optical camera frame.

        T_wc = T_wc_gl @ np.diag([
            1,-1,-1,1
        ])

        T_wf = T_wc @ np.linalg.inv(
            T_fc
        )

        pos = T_wf[:3,3]

        orn = Rotation.from_matrix(
            T_wf[:3,:3]
        ).as_quat()


        # Recover previously validated joint poses.

        candidates = []

        def add_candidate(value, origin):

            arr = np.asarray(value, dtype=float)

            if arr.ndim == 2:

                if arr.shape[1] == 6:
                    arr = arr[-1]

                elif arr.shape[0] == 6:
                    arr = arr[:, -1]

            arr = arr.reshape(-1)

            if len(arr) != 6:
                return

            if not np.isfinite(arr).all():
                return

            candidates.append(
                (arr.copy(), origin)
            )

        for saved in [
            OLD/f"S{i}"/"scan.npz",
            OLD/f"S{i}"/"motion.npz"
        ]:

            if not saved.exists():
                continue

            with np.load(saved) as data:

                print(
                    "Saved fields:",
                    saved.name,
                    data.files
                )

                for key in [
                    "q_rad",
                    "q",
                    "q_goal",
                    "q_goal_rad",
                    "q_path",
                    "joint_positions",
                    "joint_positions_rad",
                    "joint_path",
                    "trajectory",
                    "q_final",
                    "q_target"
                ]:

                    if key in data:

                        add_candidate(
                            data[key],
                            saved.name+":"+key
                        )

        expected_eye = T_wc[:3,3]
        expected_forward = T_wc[:3,2]

        def measure(q_test):

            q_test = np.asarray(q_test)

            if (
                np.any(q_test < lower)
                or np.any(q_test > upper)
            ):

                return False, np.inf, 180.0

            set_q(q_test)

            eye, forward, up = camera.pose()

            pe = float(
                np.linalg.norm(
                    eye-expected_eye
                )
            )

            ae = float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            unit(forward)
                            @ unit(expected_forward),
                            -1, 1
                        )
                    )
                )
            )

            valid = state_valid(q_test)

            return valid, pe, ae

        best = None

        best_score = np.inf

        def consider(q_test, origin):

            global best, best_score

            valid, pe, ae = measure(q_test)

            score = pe/0.008 + ae/8

            if (
                valid
                and pe <= 0.008
                and ae <= 8
                and score < best_score
            ):

                best_score = score

                best = (
                    q_test.copy(),
                    pe,
                    ae,
                    origin
                )

        for candidate, origin in candidates:

            consider(candidate, origin)

        # Fallback: multi-seed IK only when
        # no saved joint pose is acceptable.

        if best is None:

            print("Using multi-seed IK")

            rng = np.random.default_rng(
                42+i
            )

            seeds = [
                q.copy(),
                home.copy()
            ]

            seeds.extend([
                candidate
                for candidate, _ in candidates
            ])

            for _ in range(12):

                seeds.append(
                    np.clip(
                        home+rng.uniform(
                            -0.8, 0.8, size=6
                        ),
                        lower,
                        upper
                    )
                )

            for seed in seeds:

                set_q(seed)

                solution = (
                    p.calculateInverseKinematics(
                        robot,
                        flange,
                        targetPosition=pos.tolist(),
                        targetOrientation=orn.tolist(),
                        lowerLimits=lower.tolist(),
                        upperLimits=upper.tolist(),
                        jointRanges=(
                            upper-lower
                        ).tolist(),
                        restPoses=seed.tolist(),
                        maxNumIterations=1000,
                        residualThreshold=1e-8
                    )
                )

                trial = np.asarray(
                    solution[:6]
                )

                consider(
                    trial,
                    "multi_seed_ik"
                )

        if best is None:

            q_goal = q.copy()

            valid_goal = False

            position_error = 999.0
            angle_error = 180.0

            print("No valid joint pose")

        else:

            (
                q_goal,
                position_error,
                angle_error,
                origin
            ) = best

            valid_goal = True

            print(
                "Selected pose source:",
                origin
            )

        set_q(q)

        record = {
            "view":f"S{i}",
            "ik_position_error_mm":
                position_error*1000,
            "ik_angle_error_deg":
                angle_error
        }

        print(
            "\nView:",f"S{i}",
            "| IK error:",
            round(position_error*1000,3),
            "mm | Angle:",
            round(angle_error,3)
        )

        if (
            not valid_goal
            or position_error>0.008
            or angle_error>8
        ):

            record["status"] = (
                "GOAL_REJECTED"
            )

            records.append(record)

            set_q(q)

            print("Goal rejected")

            continue

        if edge_valid(q,q_goal):

            move(q,q_goal)

        elif (
            edge_valid(q,home)
            and edge_valid(home,q_goal)
        ):

            move(q,home)
            move(home,q_goal)

        else:

            record["status"] = (
                "PATH_REJECTED"
            )

            records.append(record)

            set_q(q)

            print("Path rejected")

            continue

        q = q_goal.copy()

        frame = camera.capture()

        dictionary = (
            sc.build_semantic_dictionary(
                robot
            )
        )

        semantic,colors,ids = (
            sc.semantic_segmentation(
                frame["segmentation"],
                dictionary
            )
        )

        cloud = sc.reconstruct_point_cloud(
            frame,semantic,ids
        )

        cloud = sc.voxel_downsample(
            cloud,VOXEL
        )

        folder = OUT/f"S{i}"

        folder.mkdir(exist_ok=False)

        Image.fromarray(
            frame["rgb"]
        ).save(folder/"rgb.png")

        Image.fromarray(
            colors
        ).save(folder/"semantic.png")

        Image.fromarray(
            semantic
        ).save(folder/"semantic_ids.png")

        np.savez_compressed(
            folder/"scan.npz",
            **cloud,
            q_rad=q,
            camera_position=frame["eye"],
            camera_forward=frame["forward"],
            view_matrix=frame["view"].reshape(
                4,4,order="F"
            ),
            projection_matrix=(
                frame["projection"].reshape(
                    4,4,order="F"
                )
            ),
            coordinate_frame="robot_base",
            scene_version="V11"
        )

        clouds.append(cloud)

        camera_positions.append(
            frame["eye"]
        )

        record["status"] = "SCANNED"

        record["points"] = len(
            cloud["points"]
        )

        records.append(record)

        print(
            "Scanned points:",
            record["points"]
        )

        print(
            "Semi-flexible points:",
            int(
                (cloud["labels"]==6).sum()
            )
        )

finally:

    p.disconnect()


(OUT/"scan_log.json").write_text(
    json.dumps(records,indent=2)
)

assert clouds,"No successful observations"

merged = {
    key:np.concatenate([
        cloud[key] for cloud in clouds
    ],axis=0)
    for key in clouds[0]
}

# Separate each semantic class and
# each physical object inside a voxel.

fused = sc.voxel_downsample(
    merged,VOXEL
)

xyz = fused["points"]

# Greenhouse region of interest.

mask = (
    (xyz[:,0]>=0.35)
    & (xyz[:,0]<=1.05)
    & (np.abs(xyz[:,1])<=0.48)
    & (xyz[:,2]>=0.15)
    & (xyz[:,2]<=1.20)
)

roi = {
    key:value[mask]
    for key,value in fused.items()
}

np.savez_compressed(
    OUT/"fused_map.npz",
    **fused,
    voxel_size=VOXEL,
    camera_positions=np.asarray(
        camera_positions
    ),
    coordinate_frame="robot_base",
    scene_version="V11"
)

np.savez_compressed(
    OUT/"semantic_map.npz",
    **roi,
    voxel_size=VOXEL,
    camera_positions=np.asarray(
        camera_positions
    ),
    coordinate_frame="robot_base",
    scene_version="V11"
)

sc.save_ply(
    OUT/"semantic_cloud.ply",
    roi["points"],
    roi["semantic_rgb"]
)

sc.print_statistics(roi)

fig = plt.figure(figsize=(13,8))

ax = fig.add_subplot(
    111,projection="3d"
)

for label,name in sc.CLASS_NAMES.items():

    points = roi["points"][
        roi["labels"]==label
    ]

    if not len(points):
        continue

    if len(points)>30000:

        points = points[
            np.linspace(
                0,len(points)-1,
                30000,dtype=int
            )
        ]

    ax.scatter(
        *points.T,
        s=2,
        color=sc.CLASS_COLORS[label]/255,
        label=name
    )

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")

ax.set_box_aspect([0.7,0.96,1.05])

ax.view_init(
    elev=20,azim=150
)

ax.legend(fontsize=8)

ax.set_title(
    "V11 Multi-class Semantic Mapping"
)

plt.tight_layout()

plt.savefig(
    OUT/"semantic_map.png",
    dpi=180
)

plt.close(fig)

summary = {
    "scene_version":"V11",
    "requested_views":13,
    "successful_views":len(clouds),
    "all_13_views_passed":len(clouds)==13,
    "raw_observations":len(
        merged["points"]
    ),
    "fused_points":len(
        fused["points"]
    ),
    "roi_points":len(
        roi["points"]
    ),
    "class_counts":{
        name:int(
            (roi["labels"]==label).sum()
        )
        for label,name in
        sc.CLASS_NAMES.items()
    },
    "instance_ids_preserved":True,
    "semantic_source":
        "Simulation object registry",
    "physical_contact_validated":False
}

(OUT/"summary.json").write_text(
    json.dumps(summary,indent=2)
)

print("\n===== V11 SCAN RESULT =====")

print(
    json.dumps(summary,indent=2)
)

print("Output:",OUT)
