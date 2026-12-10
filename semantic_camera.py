
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pybullet as p
import matplotlib.pyplot as plt

from PIL import Image

import tm5_greenhouse_scene as env


# =====================================================
# 1. CAMERA CONFIGURATION
# =====================================================

WIDTH = 640
HEIGHT = 480

FOV = 60.0

NEAR = 0.05
FAR = 3.0

# Camera position relative to flange
CAMERA_OFFSET = np.array([
    0.0,
    0.0,
    0.08
])

# Initial camera aiming point
LOOK_AT = np.array([
    0.65,
    0.0,
    0.65
])

OUTPUT_DIR = Path("results/semantic_scan")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CLASS_NAMES = {
    0: "Unclassified",
    1: "Tomato",
    2: "Leaf",
    3: "Rigid Structure",
    4: "Ground and Planter",
    5: "Robot"
}

CLASS_COLORS = np.array([
    [211, 177, 91],
    [224, 68, 56],
    [88, 163, 76],
    [150, 157, 166],
    [136, 105, 77],
    [73, 134, 208]
], dtype=np.uint8)


# =====================================================
# 2. BASIC FUNCTIONS
# =====================================================

def normalize(vector):

    vector = np.asarray(
        vector,
        dtype=float
    )

    norm = np.linalg.norm(vector)

    if norm < 1e-10:

        raise ValueError(
            "Cannot normalize zero vector"
        )

    return vector / norm


def rotation_matrix(quaternion):

    return np.array(
        p.getMatrixFromQuaternion(
            quaternion
        )
    ).reshape(3, 3)


def flange_pose(robot, flange):

    state = p.getLinkState(
        robot,
        flange,
        computeForwardKinematics=True
    )

    position = np.asarray(
        state[4],
        dtype=float
    )

    rotation = rotation_matrix(
        state[5]
    )

    return position, rotation


# =====================================================
# 3. EYE-IN-HAND RGB-D CAMERA
# =====================================================

class EyeInHandCamera:

    def __init__(
        self,
        robot,
        flange
    ):

        self.robot = robot
        self.flange = flange

        self.width = WIDTH
        self.height = HEIGHT

        self.near = NEAR
        self.far = FAR

        self.offset = CAMERA_OFFSET.copy()

        self.projection = (
            p.computeProjectionMatrixFOV(
                fov=FOV,
                aspect=WIDTH / HEIGHT,
                nearVal=NEAR,
                farVal=FAR
            )
        )

        # -------------------------------------------------
        # Establish a fixed camera orientation relative
        # to the flange using the initial robot pose.
        # -------------------------------------------------

        position, rotation = flange_pose(
            robot,
            flange
        )

        eye = (
            position
            + rotation @ self.offset
        )

        forward = normalize(
            LOOK_AT-eye
        )

        world_up = np.array([
            0.0, 0.0, 1.0
        ])

        if abs(
            np.dot(
                forward,
                world_up
            )
        ) > 0.98:

            world_up = np.array([
                0.0, 1.0, 0.0
            ])

        right = normalize(
            np.cross(
                forward,
                world_up
            )
        )

        up = normalize(
            np.cross(
                right,
                forward
            )
        )

        # Fixed flange-relative camera axes
        self.forward_local = (
            rotation.T @ forward
        )

        self.up_local = (
            rotation.T @ up
        )

    # -----------------------------------------------------
    # Camera world pose
    # -----------------------------------------------------

    def pose(self):

        position, rotation = flange_pose(
            self.robot,
            self.flange
        )

        eye = (
            position
            + rotation @ self.offset
        )

        forward = normalize(
            rotation @ self.forward_local
        )

        up = normalize(
            rotation @ self.up_local
        )

        return eye, forward, up

    # -----------------------------------------------------
    # Capture RGB, depth and object segmentation
    # -----------------------------------------------------

    def capture(self):

        eye, forward, up = (
            self.pose()
        )

        view = p.computeViewMatrix(
            cameraEyePosition=eye.tolist(),
            cameraTargetPosition=(
                eye+forward
            ).tolist(),
            cameraUpVector=up.tolist()
        )

        width, height, rgba, depth, seg = (
            p.getCameraImage(
                width=self.width,
                height=self.height,
                viewMatrix=view,
                projectionMatrix=self.projection,

                # Works in GUI and DIRECT modes
                renderer=p.ER_TINY_RENDERER,

                flags=(
                    p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX
                )
            )
        )

        rgb = np.asarray(
            rgba,
            dtype=np.uint8
        ).reshape(
            height,
            width,
            4
        )[:, :, :3]

        depth_buffer = np.asarray(
            depth,
            dtype=np.float64
        ).reshape(
            height,
            width
        )

        segmentation = np.asarray(
            seg,
            dtype=np.int64
        ).reshape(
            height,
            width
        )

        # Convert OpenGL depth buffer to meters
        depth_m = (
            self.far*self.near
            / (
                self.far
                - (
                    self.far-self.near
                )*depth_buffer
            )
        )

        return {
            "rgb": rgb,
            "depth_buffer": depth_buffer,
            "depth_m": depth_m,
            "segmentation": segmentation,
            "view": np.asarray(view),
            "projection": np.asarray(
                self.projection
            ),
            "eye": eye,
            "forward": forward,
            "up": up
        }


# =====================================================
# 4. SEMANTIC CLASSIFICATION
# =====================================================

def build_semantic_dictionary(robot):

    object_classes = {}

    # Tomato bodies
    for target in env.TARGETS:

        object_classes[
            target["id"]
        ] = 1

    # Leaf bodies
    for leaf in env.LEAF_REGIONS:

        object_classes[
            leaf["id"]
        ] = 2

    # Rigid metallic structures
    for segment in env.RIGID_SEGMENTS:

        if "id" in segment:

            object_classes[
                segment["id"]
            ] = 3

    # Ground, soil container and other hard objects
    for object_id in env.HARD_IDS:

        if object_id not in object_classes:

            object_classes[object_id] = 4

    # Robot
    object_classes[robot] = 5

    # Optional robot logo bodies
    for logo in getattr(
        env,
        "ROBOT_LOGOS",
        []
    ):

        object_classes[
            logo["body"]
        ] = 5

    return object_classes


def semantic_segmentation(
    segmentation,
    object_classes
):

    # Object ID occupies the lower 24 bits.
    # Background pixels are -1.

    background = (
        segmentation == -1
    )

    object_ids = (
        segmentation & (
            (1 << 24)-1
        )
    )

    semantic = np.zeros(
        segmentation.shape,
        dtype=np.uint8
    )

    for object_id, class_id in (
        object_classes.items()
    ):

        semantic[
            object_ids == object_id
        ] = class_id

    # Background is not an observed obstacle
    semantic[background] = 255

    semantic_rgb = np.zeros(
        (
            segmentation.shape[0],
            segmentation.shape[1],
            3
        ),
        dtype=np.uint8
    )

    for class_id in CLASS_NAMES:

        semantic_rgb[
            semantic == class_id
        ] = CLASS_COLORS[class_id]

    return (
        semantic,
        semantic_rgb,
        object_ids
    )


# =====================================================
# 5. DEPTH TO WORLD POINT CLOUD
# =====================================================

def reconstruct_point_cloud(
    frame,
    semantic,
    object_ids
):

    depth_buffer = frame[
        "depth_buffer"
    ]

    depth_m = frame[
        "depth_m"
    ]

    height, width = (
        depth_buffer.shape
    )

    # Pixel center coordinates
    uu, vv = np.meshgrid(
        np.arange(width),
        np.arange(height)
    )

    # Remove invalid depth, background and robot
    valid = (
        np.isfinite(depth_m)
        & (depth_buffer < 0.99999)
        & (depth_m > NEAR)
        & (depth_m < FAR)
        & (semantic != 255)
        & (semantic != 5)
    )

    # Convert pixel coordinates to OpenGL
    # normalized device coordinates
    x_ndc = (
        2.0*(uu[valid]+0.5)/width
        - 1.0
    )

    y_ndc = (
        1.0
        - 2.0*(vv[valid]+0.5)/height
    )

    z_ndc = (
        2.0*depth_buffer[valid]
        - 1.0
    )

    clip_points = np.column_stack([
        x_ndc,
        y_ndc,
        z_ndc,
        np.ones_like(x_ndc)
    ])

    # PyBullet matrices use column-major ordering
    view = frame["view"].reshape(
        4, 4,
        order="F"
    )

    projection = frame[
        "projection"
    ].reshape(
        4, 4,
        order="F"
    )

    inverse_pv = np.linalg.inv(
        projection @ view
    )

    world_h = (
        clip_points @ inverse_pv.T
    )

    points = (
        world_h[:, :3]
        / world_h[:, 3:4]
    )

    rgb = frame["rgb"][valid]

    labels = semantic[valid]

    ids = object_ids[valid]

    semantic_colors = (
        CLASS_COLORS[labels]
    )

    return {
        "points": points,
        "rgb": rgb,
        "semantic_rgb": semantic_colors,
        "labels": labels,
        "object_ids": ids
    }


# =====================================================
# 6. VOXEL DOWNSAMPLING
# =====================================================

def voxel_downsample(
    cloud,
    voxel_size=0.003
):

    points = cloud["points"]

    if len(points) == 0:

        return cloud

    voxels = np.floor(
        points / voxel_size
    ).astype(np.int64)

    # Keep semantic classes separate.
    # Different classes within a voxel are retained.
    keys = np.column_stack([
        voxels,
        cloud["labels"]
    ])

    _, indices = np.unique(
        keys,
        axis=0,
        return_index=True
    )

    indices = np.sort(indices)

    return {
        key: value[indices]
        for key, value in cloud.items()
    }


# =====================================================
# 7. SAVE POINT CLOUD
# =====================================================

def save_ply(path, points, colors):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "ply\n"
            "format ascii 1.0\n"
        )

        file.write(
            f"element vertex "
            f"{len(points)}\n"
        )

        file.write(
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )

        data = np.column_stack([
            points,
            colors
        ])

        np.savetxt(
            file,
            data,
            fmt=[
                "%.6f",
                "%.6f",
                "%.6f",
                "%d",
                "%d",
                "%d"
            ]
        )


# =====================================================
# 8. POINT CLOUD STATISTICS
# =====================================================

def print_statistics(cloud):

    points = cloud["points"]
    labels = cloud["labels"]

    print(
        "\n===== SEMANTIC SCAN ====="
    )

    print(
        "Total points:",
        len(points)
    )

    for class_id, name in (
        CLASS_NAMES.items()
    ):

        if class_id == 5:
            continue

        mask = (
            labels == class_id
        )

        count = int(mask.sum())

        print(
            f"{name:20s}: "
            f"{count:8d} points"
        )

        if count > 0:

            class_points = (
                points[mask]
            )

            print(
                "  XYZ min:",
                np.round(
                    class_points.min(
                        axis=0
                    ),
                    4
                )
            )

            print(
                "  XYZ max:",
                np.round(
                    class_points.max(
                        axis=0
                    ),
                    4
                )
            )

    print(
        "========================="
    )


# =====================================================
# 9. SAVE ALL SCAN RESULTS
# =====================================================

def save_results(
    frame,
    semantic,
    semantic_rgb,
    cloud,
    camera
):

    Image.fromarray(
        frame["rgb"]
    ).save(
        OUTPUT_DIR/"rgb.png"
    )

    Image.fromarray(
        semantic_rgb
    ).save(
        OUTPUT_DIR/"semantic.png"
    )

    Image.fromarray(
        semantic
    ).save(
        OUTPUT_DIR/"semantic_ids.png"
    )

    np.save(
        OUTPUT_DIR/"depth_m.npy",
        frame["depth_m"]
    )

    np.save(
        OUTPUT_DIR/"segmentation.npy",
        frame["segmentation"]
    )

    # Save metric depth as 16-bit millimeters
    depth_mm = np.where(
        frame["depth_buffer"] < 0.99999,
        frame["depth_m"]*1000.0,
        0
    ).astype(np.uint16)

    Image.fromarray(
        depth_mm
    ).save(
        OUTPUT_DIR/"depth_mm.png"
    )

    np.savez_compressed(
        OUTPUT_DIR/"scan_01.npz",

        points=cloud["points"],
        rgb=cloud["rgb"],

        semantic_rgb=(
            cloud["semantic_rgb"]
        ),

        labels=cloud["labels"],
        object_ids=cloud["object_ids"],

        camera_position=frame["eye"],
        camera_forward=frame["forward"],

        view_matrix=(
            frame["view"].reshape(
                4, 4,
                order="F"
            )
        ),

        projection_matrix=(
            frame["projection"].reshape(
                4, 4,
                order="F"
            )
        ),

        coordinate_frame="robot_base"
    )

    save_ply(
        OUTPUT_DIR/"pointcloud_rgb.ply",
        cloud["points"],
        cloud["rgb"]
    )

    save_ply(
        OUTPUT_DIR/"pointcloud_semantic.ply",
        cloud["points"],
        cloud["semantic_rgb"]
    )

    # Save fixed camera extrinsic parameters
    right_local = normalize(
        np.cross(
            camera.forward_local,
            camera.up_local
        )
    )

    # Optical camera frame:
    # X right, Y down, Z forward
    flange_to_camera = np.eye(4)

    flange_to_camera[:3, :3] = (
        np.column_stack([
            right_local,
            -camera.up_local,
            camera.forward_local
        ])
    )

    flange_to_camera[:3, 3] = (
        camera.offset
    )

    metadata = {
        "width": WIDTH,
        "height": HEIGHT,
        "vertical_fov_deg": FOV,
        "near_m": NEAR,
        "far_m": FAR,

        "T_flange_camera": (
            flange_to_camera.tolist()
        ),

        "coordinate_frame": "robot_base",

        "semantic_source": (
            "PyBullet object ID mask"
        ),

        "classes": CLASS_NAMES
    }

    with open(
        OUTPUT_DIR/"camera_config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print(
        "\nSaved results to:",
        OUTPUT_DIR.resolve()
    )


# =====================================================
# 10. DISPLAY CAMERA FRUSTUM
# =====================================================

def draw_camera_frustum(camera):

    eye, forward, up = (
        camera.pose()
    )

    right = normalize(
        np.cross(
            forward,
            up
        )
    )

    distance = 0.40

    center = (
        eye+forward*distance
    )

    half_height = (
        distance
        * np.tan(
            np.radians(FOV/2)
        )
    )

    half_width = (
        half_height
        * WIDTH/HEIGHT
    )

    corners = [
        center
        - right*half_width
        + up*half_height,

        center
        + right*half_width
        + up*half_height,

        center
        + right*half_width
        - up*half_height,

        center
        - right*half_width
        - up*half_height
    ]

    color = [
        0.15,
        0.45,
        0.95
    ]

    for corner in corners:

        p.addUserDebugLine(
            eye.tolist(),
            corner.tolist(),
            lineColorRGB=color,
            lineWidth=1.5
        )

    for i in range(4):

        p.addUserDebugLine(
            corners[i].tolist(),
            corners[
                (i+1)%4
            ].tolist(),
            lineColorRGB=color,
            lineWidth=1.5
        )

    p.addUserDebugLine(
        eye.tolist(),
        (
            eye+forward*0.15
        ).tolist(),
        lineColorRGB=[
            1, 0.2, 0.2
        ],
        lineWidth=3
    )


# =====================================================
# 11. SCAN RESULT FIGURE
# =====================================================

def plot_results(
    frame,
    semantic_rgb,
    cloud,
    show=False
):

    fig = plt.figure(
        figsize=(15, 10)
    )

    # RGB image
    ax1 = fig.add_subplot(
        2, 2, 1
    )

    ax1.imshow(
        frame["rgb"]
    )

    ax1.set_title(
        "RGB Image"
    )

    ax1.axis("off")

    # Depth image
    ax2 = fig.add_subplot(
        2, 2, 2
    )

    depth = frame[
        "depth_m"
    ].copy()

    depth[
        frame["depth_buffer"]
        >= 0.99999
    ] = np.nan

    depth_plot = ax2.imshow(
        depth,
        cmap="turbo",
        vmin=0.05,
        vmax=1.5
    )

    ax2.set_title(
        "Depth Image (m)"
    )

    ax2.axis("off")

    fig.colorbar(
        depth_plot,
        ax=ax2,
        fraction=0.045
    )

    # Semantic segmentation
    ax3 = fig.add_subplot(
        2, 2, 3
    )

    ax3.imshow(
        semantic_rgb
    )

    ax3.set_title(
        "Semantic Segmentation"
    )

    ax3.axis("off")

    # Semantic point cloud
    ax4 = fig.add_subplot(
        2, 2, 4,
        projection="3d"
    )

    points = cloud[
        "points"
    ]

    labels = cloud[
        "labels"
    ]

    for class_id, name in (
        CLASS_NAMES.items()
    ):

        if class_id == 5:

            continue

        mask = (
            labels == class_id
        )

        class_points = (
            points[mask]
        )

        if len(class_points) == 0:

            continue

        # Limit display density only.
        # Saved data remains unchanged.
        if len(class_points) > 15000:

            indices = np.linspace(
                0,
                len(class_points)-1,
                15000,
                dtype=int
            )

            class_points = (
                class_points[indices]
            )

        color = (
            CLASS_COLORS[class_id]
            / 255.0
        )

        ax4.scatter(
            class_points[:, 0],
            class_points[:, 1],
            class_points[:, 2],

            color=color,
            s=2,
            alpha=0.8,
            label=name
        )

    ax4.set_title(
        "Semantic Point Cloud"
    )

    ax4.set_xlabel("X (m)")
    ax4.set_ylabel("Y (m)")
    ax4.set_zlabel("Z (m)")

    ax4.set_xlim(
        -0.1, 1.2
    )

    ax4.set_ylim(
        -0.65, 0.65
    )

    ax4.set_zlim(
        0, 1.3
    )

    ax4.set_box_aspect([
        1.3, 1.3, 1.3
    ])

    ax4.view_init(
        elev=20,
        azim=150
    )

    ax4.legend(
        fontsize=7,
        loc="upper left"
    )

    fig.suptitle(
        "NTU LCL | TM5-900 Semantic Mapping",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR/"scan_summary.png",
        dpi=180,
        bbox_inches="tight"
    )

    if show:

        plt.show(
            block=False
        )

        plt.pause(0.1)

    else:

        plt.close(fig)


# =====================================================
# 12. MAIN PROGRAM
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--direct",
        action="store_true"
    )

    parser.add_argument(
        "--plot",
        action="store_true"
    )

    parser.add_argument(
        "--voxel",
        type=float,
        default=0.003
    )

    args = parser.parse_args()

    if args.voxel <= 0:

        parser.error(
            "--voxel must be positive"
        )

    p.connect(
        p.DIRECT
        if args.direct
        else p.GUI
    )

    try:

        p.setGravity(
            0, 0, -9.81
        )

        p.setTimeStep(
            1/240
        )

        if not args.direct:

            p.configureDebugVisualizer(
                p.COV_ENABLE_GUI,
                0
            )

            p.configureDebugVisualizer(
                p.COV_ENABLE_RENDERING,
                0
            )

        # Existing greenhouse environment
        env.scene()

        # Load TM5-900
        robot, joints, flange = (
            env.load_robot()
        )

        # Update robot kinematics
        p.performCollisionDetection()

        print(
            "\nFlange index:",
            flange
        )

        # Create camera
        camera = EyeInHandCamera(
            robot,
            flange
        )

        print(
            "\nCamera initialized."
        )

        print(
            "Resolution:",
            WIDTH,
            "x",
            HEIGHT
        )

        eye, forward, up = (
            camera.pose()
        )

        print(
            "Camera position:",
            np.round(eye, 4)
        )

        print(
            "Camera direction:",
            np.round(forward, 4)
        )

        # Capture RGB-D observation
        frame = camera.capture()

        # Build ideal semantic dictionary
        object_classes = (
            build_semantic_dictionary(
                robot
            )
        )

        semantic, semantic_rgb, object_ids = (
            semantic_segmentation(
                frame["segmentation"],
                object_classes
            )
        )

        # Depth to world XYZ
        cloud = reconstruct_point_cloud(
            frame,
            semantic,
            object_ids
        )

        print(
            "\nRaw point count:",
            len(cloud["points"])
        )

        cloud = voxel_downsample(
            cloud,
            voxel_size=args.voxel
        )

        print(
            "Downsampled point count:",
            len(cloud["points"])
        )

        print_statistics(
            cloud
        )

        save_results(
            frame,
            semantic,
            semantic_rgb,
            cloud,
            camera
        )

        plot_results(
            frame,
            semantic_rgb,
            cloud,
            show=(
                args.plot
                and not args.direct
            )
        )

        if args.direct:

            return

        # External camera view
        env.setup_camera(
            SimpleNamespace(
                yaw=-145,
                pitch=-15,
                distance=1.35
            )
        )

        p.configureDebugVisualizer(
            p.COV_ENABLE_RENDERING,
            1
        )

        time.sleep(0.2)

        # Display RGB-D camera viewing region
        draw_camera_frustum(
            camera
        )

        env.labels()

        # Restore NTU LCL painted-style logo
        # after scanning, so it cannot pollute the
        # environment point cloud.
        try:

            eye_view, right_view, _ = (
                env.camera_geometry()
            )

            env.project_logo(
                robot,
                eye_view,
                right_view
            )

        except Exception as error:

            print(
                "Logo warning:",
                error
            )

        print(
            "\nSingle-view scan completed."
        )

        print(
            "Robot remains stationary."
        )

        print(
            "Press Ctrl+C to exit."
        )

        while p.isConnected():

            # No robot motion during this test
            env.update_robot_logos()

            if args.plot:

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
