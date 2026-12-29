"""선수 팀 배정: 첫 프레임 한 번이 아니라 여러 프레임의 다수결로 정합니다."""
from collections import Counter


def vote_teams(votes, fallback=None):
    """votes: {선수 ID: [팀 번호, ...]} -> {선수 ID: 팀 번호}. 동점이면 먼저 나온 팀을 씁니다."""
    teams = dict(fallback or {})
    for player_id, seq in votes.items():
        if len(seq):
            teams[player_id] = Counter(seq).most_common(1)[0][0]
    return teams


def kit_team_ids(team_colors_bgr, red_team=1, other_team=2):
    """
    군집 번호를 실제 팀에 연결합니다. 붉은 정도(R - (B+G)/2)가 큰 군집이 red_team입니다.
    정답을 보지 않고 색만으로 정하므로, 점수가 높아지는 쪽으로 이름표가 바뀌지 않습니다.
    """
    redness = {k: float(c[2]) - (float(c[0]) + float(c[1])) / 2 for k, c in team_colors_bgr.items()}
    red_cluster = max(redness, key=redness.get)
    return {k: red_team if k == red_cluster else other_team for k in team_colors_bgr}
