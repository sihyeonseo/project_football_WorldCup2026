"""공에서 가장 가까운 선수의 팀에 점유를 줍니다."""
import numpy as np


def nearest_player(players, ball_box, max_distance=70.0):
    """players: {ID: [x1, y1, x2, y2]}. 상자 아래쪽 두 꼭짓점 중 공에 가까운 쪽까지의 거리를 씁니다."""
    if ball_box is None or np.isnan(ball_box).any():
        return None
    cx, cy = (ball_box[0] + ball_box[2]) / 2, (ball_box[1] + ball_box[3]) / 2
    best_id, best = None, max_distance
    for player_id, (x1, _, x2, y2) in players.items():
        d = min(np.hypot(x1 - cx, y2 - cy), np.hypot(x2 - cx, y2 - cy))
        if d < best:
            best_id, best = player_id, d
    return best_id


def judge_possession(players, ball_boxes, teams, max_distance=70.0, cuts=None, nearest=nearest_player):
    """
    프레임별 점유 팀(0=미정)을 돌려줍니다.
    가까운 선수가 없으면 직전 팀을 유지하고, 장면이 바뀌면 유지하지 않습니다.
    """
    out = np.zeros(len(players), int)
    for t, frame in enumerate(players):
        player_id = nearest(frame, ball_boxes[t], max_distance)
        if player_id is not None:
            out[t] = teams.get(player_id, 0)
        elif t and not (cuts is not None and cuts[t]):
            out[t] = out[t - 1]
    return out
