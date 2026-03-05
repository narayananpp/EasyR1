import re
from typing import Any
import json
import numpy as np

from scipy.optimize import linear_sum_assignment
# =========================
# Metadata
# =========================
REWARD_NAME = "obj_det"
REWARD_TYPE = "batch"

IOU_THRESHOLD = 0.5  # configurable


# =========================
# Extraction utilities
# =========================
def extract_answer(text: str):
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return match.group(1).strip() if match else None


def extract_json_from_answer(text: str):
    """
    Extract JSON from a model response, removing optional code fences.
    """
    answer = extract_answer(text)
    if answer is None:
        return None

    # Remove ```json ... ``` or ``` ... ``` fences if present
    answer = re.sub(r"```(?:json)?\s*(.*?)\s*```", r"\1", answer, flags=re.DOTALL)

    # Strip whitespace and parse JSON
    return json.loads(answer.strip())


# =========================
# Format reward
# =========================
def format_reward(response: str) -> float:
    pattern = re.compile(
        r"\s*<think>.*?</think>\s*<answer>.*?</answer>\s*",
        re.DOTALL,
    )
    return 1.0 if re.fullmatch(pattern, response) else 0.0


# =========================
# IoU utilities
# =========================
def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    intersection = inter_w * inter_h

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0.0


# =========================
# Detection metric (F1)
# =========================
def detection_f1_reward(response: str, ground_truth: str) -> float:
    """
    Computes F1 score using **optimal one-to-one IoU matching**.
    Penalizes:
      - extra predicted boxes (precision ↓)
      - missed GT boxes (recall ↓)
      - partial overlaps are continuous
    """
    try:
        # print("before extracting JSON", response)
        preds = extract_json_from_answer(response)
        # print("after extracting JSON", preds)
        gts = json.loads(ground_truth)
        # print("After loadinig gt", gts)

        if preds is None or gts is None:
            return 0.0

        pred_boxes = [p["bbox_2d"] for p in preds if "bbox_2d" in p]
        gt_boxes = [g["bbox_2d"] for g in gts if "bbox_2d" in g]
        
        # print(pred_boxes, gt_boxes)

        if len(pred_boxes) == 0 and len(gt_boxes) == 0:
            return 1.0
        if len(pred_boxes) == 0 or len(gt_boxes) == 0:
            return 0.0

        # Compute pairwise IoU matrix
        iou_matrix = np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float32)
        for i, p in enumerate(pred_boxes):
            for j, g in enumerate(gt_boxes):
                iou_matrix[i, j] = compute_iou(p, g)

        # Hungarian assignment maximizes total IoU
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)  # negative to maximize

        # Continuous TP sum: use IoU as partial credit
        tp_sum = 0.0
        for i, j in zip(row_ind, col_ind):
            if iou_matrix[i, j] >= IOU_THRESHOLD:
                tp_sum += iou_matrix[i, j]

        # False positives = predicted boxes not matched
        fp = len(pred_boxes) - len(row_ind)
        # False negatives = GT boxes not matched
        fn = len(gt_boxes) - len(col_ind)

        precision = tp_sum / (tp_sum + fp) if (tp_sum + fp) > 0 else 0.0
        recall = tp_sum / (tp_sum + fn) if (tp_sum + fn) > 0 else 0.0

        if precision + recall == 0:
            return 0.0

        f1 = 2 * precision * recall / (precision + recall)
        return float(f1)

    except Exception as e:
        print("Exception in detection_f1_reward:", e)
        return 0.0


# =========================
# Final score
# =========================
def compute_score(
    reward_inputs: list[dict[str, Any]],
    format_weight: float = 0.1,
) -> list[dict[str, float]]:

    scores = []
    for reward_input in reward_inputs:
        format_score = format_reward(reward_input["response"])
        accuracy_score = detection_f1_reward(
            reward_input["response"],
            reward_input["ground_truth"],  
        )

        scores.append({
            "overall": (1 - format_weight) * accuracy_score + format_weight * format_score,
            "format": format_score,
            "accuracy": accuracy_score,
        })

    return scores



