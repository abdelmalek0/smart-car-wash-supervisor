import math
import torch
import yaml
from src.structs.camera import Camera
from torchvision.ops import nms

def get_camera_config(cam: Camera) -> dict:
    # Load YAML configs
    with open("cameras.yaml", "r") as f:
        camera_configs = yaml.safe_load(f)
        
    return camera_configs[cam]


def iou(boxA: tuple[int, int, int, int], boxB: tuple[int, int, int, int]) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    areaA = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
    areaB = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])

    union = areaA + areaB - interArea
    if union <= 0:
        return 0.0
    return interArea / union

def center_of(box: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

def euclidean(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])

def safe_apply_nms(boxes: list[list[float]], scores: list[float], iou_threshold: float = 0.3):
    if not boxes:
        return [], []
    boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
    scores_tensor = torch.tensor(scores, dtype=torch.float32)
    if boxes_tensor.shape[0] == 1:
        return boxes, scores
    keep = nms(boxes_tensor, scores_tensor, iou_threshold)
    filtered_boxes = boxes_tensor[keep].tolist()
    filtered_scores = scores_tensor[keep].tolist()
    return filtered_boxes, filtered_scores

def clamp_box(x1, y1, x2, y2, w, h):
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    return x1, y1, x2, y2