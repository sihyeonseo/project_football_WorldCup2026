"""점유 정확도 채점. 판정하지 못한 프레임도 틀린 것으로 셉니다."""
import numpy as np


def score_possession(pred, gt):
    """pred, gt: 0=미정/제외, 1, 2. 팀 번호는 채점 전에 유니폼 색으로 이미 정해져 있어야 합니다."""
    pred, gt = np.asarray(pred), np.asarray(gt)
    if pred.shape != gt.shape:
        raise ValueError(f"길이가 다릅니다: pred {pred.shape}, gt {gt.shape}")
    valid = gt > 0
    judged = valid & (pred > 0)
    correct = int((pred[valid] == gt[valid]).sum())
    n, m = int(valid.sum()), int(judged.sum())
    return {
        "correct": correct,
        "valid": n,
        "judged": m,
        "accuracy_all": 100.0 * correct / n if n else float("nan"),
        "accuracy_judged": 100.0 * correct / m if m else float("nan"),
        "unjudged_rate": 100.0 * (n - m) / n if n else float("nan"),
    }


def accuracy_ceiling_by_label_flip(pred, gt):
    """
    예전 채점 방식(팀 이름표 두 가지 중 점수가 높은 쪽 선택)입니다.
    잘못된 방식이 점수를 얼마나 부풀리는지 비교하는 용도로만 씁니다.
    """
    pred = np.asarray(pred)
    flipped = np.where(pred > 0, 3 - pred, 0)
    as_is, swapped = score_possession(pred, gt), score_possession(flipped, gt)
    return (swapped, True) if swapped["correct"] > as_is["correct"] else (as_is, False)
