"""
공 후보 여러 개 중에서 경기 공의 경로를 고릅니다.

프레임마다 신뢰도 1위만 고르면 광고판 앞 예비 공이나 순간 오탐이 섞입니다.
여기서는 후보를 모두 남긴 뒤, 아래 세 가지를 합한 점수가 가장 큰 경로를 동적 계획법으로 찾습니다.
  1) 탐지 신뢰도
  2) 경기장 안에 있는가
  3) 카메라 이동을 뺀 이동 거리가 자연스러운가
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BallPathConfig:
    min_conf: float = 0.10       # 이 신뢰도에서 후보 점수가 0이 됩니다
    off_pitch_margin: float = 15.0  # 경기장 경계 밖으로 이만큼(px) 나가면 감점
    off_pitch_penalty: float = 3.0
    speed_scale: float = 25.0    # 프레임당 이동 거리(px)의 기준값
    jump_cap: float = 6.0        # 이동 감점의 상한. 오탐 하나가 뒤를 모두 막지 못하게 합니다
    max_gap: int = 30            # 이어 붙일 수 있는 최대 프레임 간격
    fill_gap: int = 30           # 선형 보간으로 채울 최대 간격


def _node_scores(cands, pitch, cfg):
    score = np.log(np.maximum(cands[:, 4], 1e-3) / cfg.min_conf)
    if pitch is not None and len(pitch):
        score = score - cfg.off_pitch_penalty * (pitch < -cfg.off_pitch_margin)
    return score


def select_ball_path(candidates, camera=None, cuts=None, pitch=None, cfg=BallPathConfig()):
    """
    candidates: 프레임별 (K, 5) 배열 [x1, y1, x2, y2, conf]
    camera:     (N, 2) 직전 프레임 대비 화면 이동량(px)
    cuts:       (N,) 장면이 바뀐 첫 프레임이면 True
    pitch:      프레임별 (K,) 경기장 경계까지의 부호 있는 거리(px, 안쪽이 양수)
    반환: (N, 4) bbox 배열. 공을 정하지 못한 프레임은 NaN
    """
    n = len(candidates)
    camera = np.zeros((n, 2)) if camera is None else np.asarray(camera, float)
    cuts = np.zeros(n, bool) if cuts is None else np.asarray(cuts, bool)
    offset = np.cumsum(camera, axis=0)
    shot = np.cumsum(cuts)

    centers, best, back = [], [], []
    top_prev = (0.0, None)  # 지금까지 가장 좋은 경로의 점수와 끝점
    top_until = []
    for t in range(n):
        c = np.asarray(candidates[t], float).reshape(-1, 5)
        xy = np.stack([(c[:, 0] + c[:, 2]) / 2, (c[:, 1] + c[:, 3]) / 2], 1) - offset[t]
        node = _node_scores(c, None if pitch is None else np.asarray(pitch[t], float), cfg)
        # 새로 시작: 앞의 최고 경로에 이동 감점 상한만 내고 이어 붙입니다
        value = node + top_prev[0] - (cfg.jump_cap if top_prev[1] is not None else 0.0)
        prev = [top_prev[1]] * len(c)
        for u in range(max(0, t - cfg.max_gap), t):
            if not len(centers[u]) or not len(c):
                continue
            if shot[u] != shot[t]:
                penalty = np.zeros((len(c), len(centers[u])))
            else:
                dist = np.linalg.norm(xy[:, None] - centers[u][None], axis=2)
                penalty = np.minimum((dist / (t - u) / cfg.speed_scale) ** 2, cfg.jump_cap)
            total = best[u][None] - penalty
            j = total.argmax(1)
            cand_value = node + total[np.arange(len(c)), j]
            for k in np.where(cand_value > value)[0]:
                value[k], prev[k] = cand_value[k], (u, int(j[k]))
        centers.append(xy)
        best.append(value)
        back.append(prev)
        if len(c) and value.max() > top_prev[0]:
            top_prev = (float(value.max()), (t, int(value.argmax())))
        top_until.append(top_prev)

    boxes = np.full((n, 4), np.nan)
    point = top_prev[1]
    while point is not None:
        t, k = point
        boxes[t] = np.asarray(candidates[t], float).reshape(-1, 5)[k, :4]
        point = back[t][k]
    return _fill_short_gaps(boxes, shot, cfg.fill_gap)


def _fill_short_gaps(boxes, shot, limit):
    """같은 장면 안의 짧은 빈칸만 채웁니다. 앞이나 뒤를 복사해 늘리지 않습니다."""
    out = boxes.copy()
    known = np.where(~np.isnan(boxes[:, 0]))[0]
    for a, b in zip(known[:-1], known[1:]):
        if 1 < b - a <= limit and shot[a] == shot[b]:
            w = (np.arange(a + 1, b) - a)[:, None] / (b - a)
            out[a + 1 : b] = boxes[a] * (1 - w) + boxes[b] * w
    return out
