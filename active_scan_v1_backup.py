
import argparse
import csv
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybullet as p
import matplotlib.pyplot as plt

from PIL import Image

import tm5_greenhouse_scene as env
import semantic_camera as sc
import safe_space as ss


# =====================================================
# 1. CONFIGURATION
# =====================================================

OUTPUT = Path("results/active_scan")

# General workspace observation center,
# not a specific tomato position.
LOOK_AT = np.array([
    0.70, 0.0, 0.65
])

IK_POSITION_TOL = 0.008
IK_ANGLE_TOL = np.radians(8)

VOXEL_SIZE = 0.003

# Candidate optical camera positions
SCAN_X = 0.30

SCAN_Y = [
    -0.30,
     0.00,
     0.30
]

SCAN_Z = [
    0.95,
    0.65,
    0.35
]


# =====================================================
# 2. ROTATION UTILITIES
# =====================================================

def unit(v):

    v = np.asarray(v, float)

    return v/max(
        np.linalg.norm(v),
        1e-12
    )


def rotation_to_quaternion(R):

    # Convert a rotation matrix into
    # PyBullet quaternion order: x, y, z, w.

    K = np.array([
        [
            R[0, 0]-R[1, 1]-R[2, 2],
            R[1, 0]+R[0, 1],
            R[2, 0]+R[0, 2],
            R[2, 1]-R[1, 2]
        ],
        [
            R[1, 0]+R[0, 1],
            R[1, 1]-R[0, 0]-R[2, 2],
            R[2, 1]+R[1, 2],
            R[0, 2]-R[2, 0]
        ],
        [
            R[2, 0]+R[0, 2],
            R[2, 1]+R[1, 2],
            R[2, 2]-R[0, 0]-R[1, 1],
            R[1, 0]-R[0, 1]
        ],
        [
            R[2, 1]-R[1, 2],
            R[0, 2]-R[2, 0],
            R[1, 0]-R[0, 1],
            np.trace(R)
        ]
    ])/3.0

    values, vectors = (
        np.linalg.eigh(K)
    )

    q = vectors[
        :, np.argmax(values)
    ]

    if q[3] < 0:

        q = -q

    return q.tolist()


# =====================================================
# 3. CAMERA EXTRINSIC TRANSFORMATION
# =====================================================

def camera_extrinsic(camera):

    forward = unit(
        camera.forward_local
    )

    up = unit(
        camera.up_local
    )

    right = unit(
        np.cross(forward, up)
    )

    up = unit(
        np.cross(right, forward)
    )

    # Optical frame:
    # X right, Y down, Z forward
    T = np.eye(4)

    T[:3, :3] = (
        np.column_stack([
            right,
            -up,
            forward
        ])
    )

    T[:3, 3] = camera.offset

    return T


def desired_camera_pose(
    eye,
    yaw=0,
    pitch=0,
    roll=0
):

    eye = np.asarray(eye, dtype=float)

    forward = unit(LOOK_AT-eye)

    up_ref = np.array([0.0, 0.0, 1.0])

    if abs(np.dot(forward, up_ref)) > 0.98:
        up_ref = np.array([0.0, 1.0, 0.0])

    right = unit(np.cross(forward, up_ref))
    up = unit(np.cross(right, forward))

    R = np.column_stack([
        right,
        -up,
        forward
    ])

    y, t, r = np.radians([
        yaw, pitch, roll
    ])

    # Optical-frame yaw
    Ry = np.array([
        [np.cos(y), 0, np.sin(y)],
        [0, 1, 0],
        [-np.sin(y), 0, np.cos(y)]
    ])

    # Optical-frame pitch
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(t), -np.sin(t)],
        [0, np.sin(t), np.cos(t)]
    ])

    # Optical-frame roll
    Rz = np.array([
        [np.cos(r), -np.sin(r), 0],
        [np.sin(r), np.cos(r), 0],
        [0, 0, 1]
    ])

    R = R @ Ry @ Rx @ Rz

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = eye

    return T

# =====================================================
# 5. CANDIDATE CAMERA POSITIONS
# =====================================================

def create_candidates():

    candidates = []
    index = 1

    for z in SCAN_Z:

        for y in SCAN_Y:

            candidates.append({
                "name": f"P{index}",
                "eye": np.array([
                    SCAN_X,
                    y,
                    z
                ])
            })

            index += 1

    return candidates


# =====================================================
# 6. CANDIDATE VISUALIZATION
# =====================================================

def draw_candidate(candidate, status):

    eye = candidate["eye"]

    colors = {
        "pending": [0.55, 0.55, 0.55],
        "accepted": [0.10, 0.75, 0.25],
        "rejected": [0.95, 0.20, 0.15]
    }

    color = colors[status]

    items = []

    items.append(
        p.addUserDebugPoints(
            [eye.tolist()],
            [color],
            pointSize=9,
            lifeTime=0
        )
    )

    items.append(
        p.addUserDebugText(
            candidate["name"],
            (
                eye+[0, 0, 0.035]
            ).tolist(),
            textColorRGB=color,
            textSize=0.9
        )
    )

    return items


# =====================================================
# 7. SEMANTIC VOXEL MAP
# =====================================================

class SemanticMap:

    def __init__(self, voxel_size):

        self.voxel_size = voxel_size
        self.data = {}

    def integrate(self, cloud):

        before = len(self.data)

        cloud = sc.voxel_downsample(
            cloud,
            voxel_size=self.voxel_size
        )

        points = cloud["points"]

        voxels = np.floor(
            points/self.voxel_size
        ).astype(np.int64)

        for i in range(len(points)):

            key = (
                int(voxels[i, 0]),
                int(voxels[i, 1]),
                int(voxels[i, 2]),
                int(cloud["labels"][i])
            )

            if key not in self.data:

                self.data[key] = {
                    "point_sum": (
                        points[i].copy()
                    ),
                    "rgb_sum": (
                        cloud["rgb"][i]
                        .astype(float)
                    ),
                    "label": int(
                        cloud["labels"][i]
                    ),
                    "count": 1
                }

            else:

                cell = self.data[key]

                cell["point_sum"] += (
                    points[i]
                )

                cell["rgb_sum"] += (
                    cloud["rgb"][i]
                )

                cell["count"] += 1

        after = len(self.data)

        return after-before, after

    def export(self):

        points = []
        rgb = []
        labels = []
        counts = []

        for cell in self.data.values():

            n = cell["count"]

            points.append(
                cell["point_sum"]/n
            )

            rgb.append(
                cell["rgb_sum"]/n
            )

            labels.append(
                cell["label"]
            )

            counts.append(n)

        labels = np.asarray(
            labels,
            dtype=np.uint8
        )

        return {
            "points": np.asarray(
                points,
                dtype=float
            ).reshape(-1, 3),

            "rgb": np.asarray(
                rgb,
                dtype=np.uint8
            ).reshape(-1, 3),

            "labels": labels,

            "semantic_rgb": (
                sc.CLASS_COLORS[labels]
            ),

            "observation_counts": (
                np.asarray(counts)
            )
        }


# =====================================================
# 8. CAPTURE AND SAVE ONE SCAN
# =====================================================

def capture_scan(
    camera,
    robot,
    name,
    semantic_map
):

    folder = OUTPUT/name
    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    frame = camera.capture()

    dictionary = (
        sc.build_semantic_dictionary(
            robot
        )
    )

    semantic, semantic_rgb, ids = (
        sc.semantic_segmentation(
            frame["segmentation"],
            dictionary
        )
    )

    cloud = sc.reconstruct_point_cloud(
        frame,
        semantic,
        ids
    )

    cloud = sc.voxel_downsample(
        cloud,
        VOXEL_SIZE
    )

    new_voxels, total_voxels = (
        semantic_map.integrate(cloud)
    )

    Image.fromarray(
        frame["rgb"]
    ).save(folder/"rgb.png")

    Image.fromarray(
        semantic_rgb
    ).save(folder/"semantic.png")

    Image.fromarray(
        semantic
    ).save(folder/"semantic_ids.png")

    np.savez_compressed(
        folder/"scan.npz",

        points=cloud["points"],
        rgb=cloud["rgb"],
        labels=cloud["labels"],
        object_ids=cloud["object_ids"],

        depth_m=frame["depth_m"],
        depth_buffer=frame["depth_buffer"],

        segmentation=(
            frame["segmentation"]
        ),

        semantic_image=semantic,

        camera_position=frame["eye"],
        camera_forward=frame["forward"],

        view_matrix=(
            frame["view"].reshape(
                4, 4, order="F"
            )
        ),

        projection_matrix=(
            frame["projection"].reshape(
                4, 4, order="F"
            )
        ),

        coordinate_frame="robot_base"
    )

    sc.save_ply(
        folder/"semantic_cloud.ply",
        cloud["points"],
        cloud["semantic_rgb"]
    )

    print(
        f"  Scan points: "
        f"{len(cloud['points'])}"
    )

    print(
        f"  New semantic voxels: "
        f"{new_voxels}"
    )

    print(
        f"  Total semantic voxels: "
        f"{total_voxels}"
    )

    return (
        cloud,
        new_voxels,
        total_voxels
    )


# =====================================================
# 9. FUSED MAP OUTPUT
# =====================================================

def save_fused_map(
    semantic_map,
    records
):

    cloud = semantic_map.export()

    np.savez_compressed(
        OUTPUT/"fused_map.npz",
        **cloud,
        voxel_size=VOXEL_SIZE,
        coordinate_frame="robot_base"
    )

    sc.save_ply(
        OUTPUT/"fused_rgb.ply",
        cloud["points"],
        cloud["rgb"]
    )

    sc.save_ply(
        OUTPUT/"fused_semantic.ply",
        cloud["points"],
        cloud["semantic_rgb"]
    )

    fieldnames = [
        "name",
        "status",
        "reason",
        "ik_error_mm",
        "angle_error_deg",
        "scan_points",
        "new_voxels",
        "total_voxels",
        "scan_time_s"
    ]

    with open(
        OUTPUT/"scan_log.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)

    sc.print_statistics(cloud)

    return cloud


# =====================================================
# 10. RESULT FIGURE
# =====================================================

def plot_map(
    cloud,
    records,
    camera_positions,
    show=False
):

    fig = plt.figure(
        figsize=(15, 7)
    )

    ax1 = fig.add_subplot(
        1, 2, 1,
        projection="3d"
    )

    for class_id, name in (
        sc.CLASS_NAMES.items()
    ):

        mask = (
            cloud["labels"]
            == class_id
        )

        points = cloud["points"][mask]

        if len(points) == 0:

            continue

        if len(points) > 25000:

            indices = np.linspace(
                0,
                len(points)-1,
                25000,
                dtype=int
            )

            points = points[indices]

        ax1.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],

            color=(
                sc.CLASS_COLORS[class_id]
                /255.0
            ),

            s=2,
            alpha=0.85,
            label=name
        )

    if camera_positions:

        positions = np.asarray(
            camera_positions
        )

        ax1.plot(
            positions[:, 0],
            positions[:, 1],
            positions[:, 2],
            "b-o",
            linewidth=1.5,
            markersize=4,
            label="Camera observations"
        )

    ax1.set_title(
        "Fused Semantic Point Cloud"
    )

    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")

    ax1.set_xlim(-0.1, 1.25)
    ax1.set_ylim(-0.65, 0.65)
    ax1.set_zlim(0, 1.3)

    ax1.set_box_aspect(
        [1.35, 1.30, 1.30]
    )

    ax1.view_init(
        elev=20,
        azim=150
    )

    ax1.legend(
        fontsize=7
    )

    # Map growth
    ax2 = fig.add_subplot(
        1, 2, 2
    )

    successful = [
        r for r in records
        if r["status"] == "SCANNED"
    ]

    if successful:

        names = [
            r["name"]
            for r in successful
        ]

        totals = [
            r["total_voxels"]
            for r in successful
        ]

        gains = [
            r["new_voxels"]
            for r in successful
        ]

        x = np.arange(
            len(names)
        )

        ax2.bar(
            x,
            gains,
            alpha=0.5,
            label="New semantic voxels"
        )

        ax2.plot(
            x,
            totals,
            "-o",
            linewidth=2,
            label="Accumulated voxels"
        )

        ax2.set_xticks(
            x, names
        )

        ax2.legend()

    ax2.set_title(
        "Semantic Map Growth"
    )

    ax2.set_xlabel(
        "Scan position"
    )

    ax2.set_ylabel(
        "Semantic voxel count"
    )

    ax2.grid(
        alpha=0.25
    )

    fig.suptitle(
        "NTU LCL | TM5-900 Active Semantic Mapping",
        fontsize=15
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT/"mapping_summary.png",
        dpi=180,
        bbox_inches="tight"
    )

    if show:

        plt.show(block=False)
        plt.pause(0.1)

    else:

        plt.close(fig)


# =====================================================
# 11. MAIN
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--direct",
        action="store_true"
    )

    parser.add_argument(
        "--check-only",
        action="store_true"
    )

    parser.add_argument(
        "--reset-start",
        action="store_true"
    )

    parser.add_argument(
        "--plot",
        action="store_true"
    )

    parser.add_argument(
        "--no-logo",
        action="store_true"
    )

    args = parser.parse_args()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    p.connect(
        p.DIRECT if args.direct
        else p.GUI,
        options=(
            "--background_color_red=0.90 "
            "--background_color_green=0.92 "
            "--background_color_blue=0.94"
        )
    )

    try:

        p.setGravity(0, 0, -9.81)

        if not args.direct:

            p.configureDebugVisualizer(
                p.COV_ENABLE_GUI, 0
            )

            p.configureDebugVisualizer(
                p.COV_ENABLE_RENDERING, 0
            )

        env.scene()

        robot, joints, flange = (
            env.load_robot()
        )

        camera = sc.EyeInHandCamera(
            robot,
            flange
        )

        ground = (
            env.HARD_IDS[0]
            if env.HARD_IDS
            else None
        )

        checker = ss.SafetyChecker(
            robot,
            joints,
            camera,
            ground
        )

        q_start = ss.get_q(
            robot, joints
        )

        candidates = (
            create_candidates()
        )

        if not args.direct:

            env.setup_camera(
                SimpleNamespace(
                    yaw=-145,
                    pitch=-15,
                    distance=1.60
                )
            )

            p.configureDebugVisualizer(
                p.COV_ENABLE_RENDERING, 1
            )

            time.sleep(0.2)

            ss.draw_safe_space()

            for candidate in candidates:

                candidate["debug"] = (
                    draw_candidate(
                        candidate,
                        "pending"
                    )
                )

            if not args.no_logo:

                try:

                    eye, right, _ = (
                        env.camera_geometry()
                    )

                    env.project_logo(
                        robot, eye, right
                    )

                except Exception as error:

                    print(
                        "Logo warning:",
                        error
                    )

        # Initial configuration must be safe
        home_safe, reason = (
            checker.check_current()
        )

        print(
            "\n===== INITIAL SAFETY ====="
        )

        print(
            "Camera position:",
            np.round(
                camera.pose()[0],
                4
            )
        )

        print(
            "Initial state:",
            home_safe,
            reason
        )

        # Optional simulation-only initialization.
        # This is not a planned robot movement.
        if (
            not home_safe
            and args.reset_start
        ):

            print(
                "\nSearching safe initial state..."
            )

            ordered = sorted(
                candidates,
                key=lambda c: (
                    np.linalg.norm(
                        c["eye"]
                        - np.array([
                            SCAN_X, 0, 0.65
                        ])
                    )
                )
            )

            for candidate in ordered:

                solutions, _, _ = (
                    solve_camera_ik(
                        robot,
                        joints,
                        flange,
                        camera,
                        checker,
                        candidate["eye"],
                        q_start
                    )
                )

                if solutions:

                    q_start = (
                        solutions[0]["q"]
                    )

                    ss.set_q(
                        robot,
                        joints,
                        q_start
                    )

                    home_safe, reason = (
                        checker.check_current()
                    )

                    if home_safe:

                        print(
                            "Simulation reset to",
                            candidate["name"]
                        )

                        print(
                            "Reset is not a "
                            "validated motion."
                        )

                        break

        if not home_safe:

            print(
                "\nSTOP: Initial robot pose "
                "is outside the safe region "
                "or violates a safety check."
            )

            print(
                "Reason:", reason
            )

            print(
                "No scanning movement executed."
            )

            return

        # Keep the robot camera mount unchanged.
        # Start with the current observation.
        semantic_map = SemanticMap(
            VOXEL_SIZE
        )

        records = []
        camera_positions = []

        current_q = q_start.copy()

        start_time = time.perf_counter()

        if not args.check_only:

            print(
                "\n===== INITIAL SCAN ====="
            )

            tick = time.perf_counter()

            cloud, gain, total = (
                capture_scan(
                    camera,
                    robot,
                    "P0",
                    semantic_map
                )
            )

            camera_positions.append(
                camera.pose()[0].copy()
            )

            records.append({
                "name": "P0",
                "status": "SCANNED",
                "reason": "Initial view",
                "ik_error_mm": "",
                "angle_error_deg": "",
                "scan_points": len(
                    cloud["points"]
                ),
                "new_voxels": gain,
                "total_voxels": total,
                "scan_time_s": round(
                    time.perf_counter()-tick,
                    4
                )
            })

        # Serpentine scanning order
        # Avoid unnecessary long lateral movements
        order = [
            0, 1, 2,
            5, 4, 3,
            6, 7, 8
        ]

        for index in order:

            candidate = candidates[index]
            name = candidate["name"]
            eye = candidate["eye"]

            tick = time.perf_counter()

            print(
                f"\n===== {name} ====="
            )

            print(
                "Camera target:",
                eye
            )

            solutions, best_error, reason = (
                solve_camera_ik(
                    robot,
                    joints,
                    flange,
                    camera,
                    checker,
                    eye,
                    current_q
                )
            )

            selected = None

            # Try alternative IK solutions
            # until a safe path is found.
            for solution in solutions:

                safe, path_reason = (
                    checker.check_path(
                        current_q,
                        solution["q"]
                    )
                )

                if safe:

                    selected = solution
                    reason = path_reason
                    break

                reason = path_reason

            record = {
                "name": name,
                "status": "REJECTED",
                "reason": reason,
                "ik_error_mm": (
                    best_error*1000
                ),
                "angle_error_deg": "",
                "scan_points": 0,
                "new_voxels": 0,
                "total_voxels": len(
                    semantic_map.data
                ),
                "scan_time_s": 0
            }

            if not args.direct:

                for item in candidate["debug"]:

                    p.removeUserDebugItem(item)

                candidate["debug"] = (
                    draw_candidate(
                        candidate,
                        (
                            "accepted"
                            if selected is not None
                            else "rejected"
                        )
                    )
                )

            if selected is None:

                print(
                    "REJECTED:", reason
                )

                records.append(record)
                continue

            goal_q = selected["q"]

            record["ik_error_mm"] = (
                selected["position_error"]
                *1000
            )

            record["angle_error_deg"] = (
                np.degrees(
                    selected["angle_error"]
                )
            )

            print(
                "Position error:",
                round(
                    record["ik_error_mm"],
                    2
                ),
                "mm"
            )

            print(
                "Orientation error:",
                round(
                    record["angle_error_deg"],
                    2
                ),
                "deg"
            )

            print(
                "Path:", reason
            )

            if args.check_only:

                record["status"] = (
                    "SAFE_CANDIDATE"
                )

                records.append(record)

                # No physical or animated movement.
                # Every candidate is tested from start.
                continue

            previous_eye = (
                camera.pose()[0].copy()
            )

            # Execute only the validated path.
            ss.move_kinematic(
                robot,
                joints,
                current_q,
                goal_q,
                callback=(
                    env.update_robot_logos
                ),
                delay=(
                    0 if args.direct
                    else 0.015
                )
            )

            current_q = goal_q.copy()

            actual_eye = (
                camera.pose()[0].copy()
            )

            camera_positions.append(
                actual_eye
            )

            if not args.direct:

                p.addUserDebugLine(
                    previous_eye.tolist(),
                    actual_eye.tolist(),
                    [0.10, 0.45, 1.0],
                    lineWidth=2
                )

                sc.draw_camera_frustum(
                    camera
                )

            cloud, gain, total = (
                capture_scan(
                    camera,
                    robot,
                    name,
                    semantic_map
                )
            )

            record.update({
                "status": "SCANNED",
                "scan_points": len(
                    cloud["points"]
                ),
                "new_voxels": gain,
                "total_voxels": total,
                "scan_time_s": round(
                    time.perf_counter()-tick,
                    4
                )
            })

            records.append(record)

        # -------------------------------------------------
        # Final output
        # -------------------------------------------------

        print(
            "\n===== ACTIVE SCAN SUMMARY ====="
        )

        for record in records:

            print(
                f"{record['name']:3s} | "
                f"{record['status']:15s} | "
                f"{record['reason']}"
            )

        accepted = sum(
            r["status"] in [
                "SCANNED",
                "SAFE_CANDIDATE"
            ]
            for r in records
            if r["name"] != "P0"
        )

        print(
            "Accepted candidates:",
            accepted,
            "/",
            len(candidates)
        )

        print(
            "Elapsed wall time:",
            round(
                time.perf_counter()
                - start_time,
                3
            ),
            "s"
        )

        fused = save_fused_map(
            semantic_map,
            records
        )

        if not args.check_only:

            plot_map(
                fused,
                records,
                camera_positions,
                show=(
                    args.plot
                    and not args.direct
                )
            )

        print(
            "Results:",
            OUTPUT.resolve()
        )

        if args.direct:

            return

        print(
            "Press Ctrl+C to close."
        )

        while p.isConnected():

            env.update_robot_logos()

            if (
                args.plot
                and not args.check_only
            ):

                plt.pause(0.03)

            else:

                time.sleep(0.03)

    except KeyboardInterrupt:

        pass

    finally:

        if p.isConnected():

            p.disconnect()


if __name__ == "__main__":

    main()
