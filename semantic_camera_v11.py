import numpy as np

import semantic_camera as base
import tm5_greenhouse_scene_v11 as env


CLASS_NAMES = dict(env.LABEL_NAMES)

CLASS_COLORS = np.zeros(
    (256,3),dtype=np.uint8
)

for label,color in env.SEMANTIC_COLORS.items():

    CLASS_COLORS[label] = np.rint(
        np.asarray(color[:3])*255
    ).astype(np.uint8)

CLASS_COLORS[255] = [235,235,235]

# Synchronize legacy reconstruction palette.
base.CLASS_COLORS = CLASS_COLORS.copy()
base.CLASS_NAMES = dict(CLASS_NAMES)



def __getattr__(name):

    return getattr(base,name)


def build_semantic_dictionary(robot):

    dictionary = {
        int(body):int(record["label"])
        for body,record
        in env.OBJECT_REGISTRY.items()
    }

    dictionary[int(robot)] = 5

    for logo in getattr(
        env,"ROBOT_LOGOS",[]
    ):

        dictionary[int(logo["body"])] = 5

    return dictionary


def semantic_segmentation(
    segmentation,
    object_classes
):

    segmentation = np.asarray(
        segmentation,dtype=np.int64
    )

    background = segmentation == -1

    object_ids = (
        segmentation & ((1<<24)-1)
    )

    semantic = np.zeros(
        segmentation.shape,
        dtype=np.uint8
    )

    for body,label in object_classes.items():

        semantic[
            object_ids==body
        ] = label

    semantic[background] = 255

    object_ids[background] = -1

    semantic_rgb = CLASS_COLORS[
        semantic
    ]

    return (
        semantic,
        semantic_rgb,
        object_ids
    )


def reconstruct_point_cloud(
    frame,
    semantic,
    object_ids
):

    cloud = base.reconstruct_point_cloud(
        frame,
        semantic,
        object_ids
    )

    cloud["semantic_rgb"] = (
        CLASS_COLORS[cloud["labels"]]
    )

    return cloud


def voxel_downsample(
    cloud,
    voxel_size=0.003
):

    points = cloud["points"]

    if len(points)==0:

        return cloud

    voxels = np.floor(
        points/voxel_size
    ).astype(np.int64)

    keys = np.column_stack([
        voxels,
        cloud["labels"],
        cloud["object_ids"]
    ])

    _,indices = np.unique(
        keys,
        axis=0,
        return_index=True
    )

    indices = np.sort(indices)

    return {
        key:value[indices]
        for key,value in cloud.items()
    }


def print_statistics(cloud):

    print("\n===== V11 SEMANTIC STATISTICS =====")

    labels = cloud["labels"]

    for label,name in CLASS_NAMES.items():

        count = int(
            (labels==label).sum()
        )

        print(
            f"{label:3d} | "
            f"{name:24s} | "
            f"{count:8d}"
        )

    print("Total points:",len(labels))
