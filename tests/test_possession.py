import numpy as np

from possession import (
    BallPathConfig,
    accuracy_ceiling_by_label_flip,
    judge_possession,
    kit_team_ids,
    score_possession,
    select_ball_path,
    vote_teams,
)


def box(x, y, conf=0.5, r=6):
    return [x - r, y - r, x + r, y + r, conf]


def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def test_first_false_detection_does_not_block_real_ball():
    """실제로 겪은 오류: 첫 오탐이 기준점이 되어 뒤의 진짜 공이 모두 버려졌습니다."""
    cands = [np.array([box(6, 386, 0.3)])] * 3 + [np.array([box(647 + 2 * i, 440)]) for i in range(60)]
    path = select_ball_path(cands)
    assert np.allclose(center(path[10]), (647 + 2 * 7, 440))
    assert not np.isnan(path[3:]).any()


def test_static_penalty_ignores_spare_ball_when_enabled():
    camera = np.zeros((120, 2))
    camera[1:, 0] = 4  # 카메라가 움직여 예비 공도 화면에서는 움직입니다
    cands = [np.array([box(300 + 9 * i, 400, 0.35), box(200 + 4 * i, 100, 0.8)]) for i in range(120)]
    path = select_ball_path(cands, camera=camera, cfg=BallPathConfig(static_penalty=3.0))
    assert np.allclose(center(path[60]), (300 + 9 * 60, 400))


def test_camera_pan_is_not_treated_as_ball_jump():
    camera = np.zeros((30, 2))
    camera[1:, 0] = 60
    cands = [np.array([box(100 + 60 * i, 400, 0.3)]) for i in range(30)]
    path = select_ball_path(cands, camera=camera)
    assert not np.isnan(path).any()


def test_long_gap_is_left_empty():
    cands = [np.array([box(100, 100)])] + [np.zeros((0, 5))] * 80 + [np.array([box(120, 100)])]
    path = select_ball_path(cands)
    assert np.isnan(path[40]).all()


def test_no_candidates():
    assert np.isnan(select_ball_path([np.zeros((0, 5))] * 5)).all()


def test_team_is_decided_by_majority_not_first_frame():
    assert vote_teams({101: [2, 1, 1, 1], 7: [2, 2, 1]}) == {101: 1, 7: 2}


def test_team_name_comes_from_kit_colour():
    colours = {1: (210, 212, 215), 2: (50, 45, 190)}
    assert kit_team_ids(colours, red_team=1, other_team=2) == {1: 2, 2: 1}


def test_unjudged_frames_count_as_wrong():
    s = score_possession([0, 0, 1, 2], [1, 1, 1, 1])
    assert (s["accuracy_all"], s["accuracy_judged"], s["unjudged_rate"]) == (25.0, 50.0, 50.0)


def test_label_flip_inflates_score():
    """두 팀이 완전히 뒤바뀐 예측도 예전 방식에서는 100점이 됩니다."""
    gt, pred = [1, 1, 2, 2], [2, 2, 1, 1]
    assert score_possession(pred, gt)["accuracy_all"] == 0
    old, flipped = accuracy_ceiling_by_label_flip(pred, gt)
    assert flipped and old["accuracy_all"] == 100


def test_possession_is_held_but_reset_on_cut():
    players = [{1: [90, 50, 110, 100]}, {}, {}]
    ball = np.array([[95, 95, 105, 105], [np.nan] * 4, [np.nan] * 4])
    assert judge_possession(players, ball, {1: 2}).tolist() == [2, 2, 2]
    assert judge_possession(players, ball, {1: 2}, cuts=[False, True, False]).tolist() == [2, 0, 0]
