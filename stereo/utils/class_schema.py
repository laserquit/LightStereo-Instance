"""Shared class metadata and ID conversion for KITTI2015-IS.

Annotation files keep their historical IDs 1--5 and reserve 0 as ``none``.
YOLO heads, however, use contiguous foreground IDs and no explicit background
output, so the model uses IDs 0--4 internally.
"""

KITTI_INSTANCE_CLASS_NAMES = (
    "none",
    "car",
    "trunk",
    "bus",
    "bicycle",
    "person",
)

KITTI_INSTANCE_MODEL_CLASS_NAMES = KITTI_INSTANCE_CLASS_NAMES[1:]
KITTI_INSTANCE_NUM_OUTPUTS = len(KITTI_INSTANCE_MODEL_CLASS_NAMES)


def annotation_id_to_model_id(class_id: int) -> int:
    """Map an annotation ID in [1, 5] to a YOLO model ID in [0, 4]."""
    class_id = int(class_id)
    if not 1 <= class_id < len(KITTI_INSTANCE_CLASS_NAMES):
        raise ValueError(f"Invalid KITTI2015-IS annotation class ID: {class_id}")
    return class_id - 1


def model_id_to_annotation_id(class_id: int) -> int:
    """Map a YOLO model ID in [0, 4] back to the annotation schema."""
    class_id = int(class_id)
    if not 0 <= class_id < KITTI_INSTANCE_NUM_OUTPUTS:
        raise ValueError(f"Invalid KITTI2015-IS model class ID: {class_id}")
    return class_id + 1


def model_ids_to_annotation_ids(class_ids):
    """Vectorized ID conversion for tensors or NumPy-like arrays."""
    return class_ids + 1
