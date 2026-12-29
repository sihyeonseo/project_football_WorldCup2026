"""
점유 정확도 재현 스크립트.

1) 저장된 예측만으로 README 표 재현 (영상, GPU 불필요)
    python experiments/eval_possession.py

2) 탐지 특징 파일에서 예측을 다시 만들고 채점
    python experiments/eval_possession.py --features features.pkl --save
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from possession import (  # noqa: E402
    BallPathConfig,
    accuracy_ceiling_by_label_flip,
    judge_possession,
    kit_team_ids,
    score_possession,
    select_ball_path,
    vote_teams,
)

LABELS = HERE / "data" / "possession_labels.json"
PREDICTIONS = HERE / "data" / "possession_predictions.json"


def build_labels(segments, n, fps):
    gt = np.zeros(n, int)
    for start, end, team in segments:
        gt[int(start * fps) : min(n, int(end * fps))] = team
    return gt


def rle(seq):
    seq = np.asarray(seq)
    edge = np.r_[0, np.where(np.diff(seq) != 0)[0] + 1, len(seq)]
    return [[int(seq[a]), int(b - a)] for a, b in zip(edge[:-1], edge[1:])]


def unrle(pairs):
    return np.concatenate([np.full(k, v) for v, k in pairs])


def top1_ball(balls, min_conf=0.2, reset_after=10):
    """예전 방식: 프레임당 신뢰도 1위 하나만 고른 뒤 급점프 제거, 선형 보간, 앞뒤 복사."""
    import pandas as pd

    n, box = len(balls), np.full((len(balls), 4), np.nan)
    for t, c in enumerate(balls):
        c = c[c[:, 4] >= min_conf] if len(c) else c
        if len(c):
            box[t] = c[c[:, 4].argmax(), :4]
    last, last_t, rejects = None, None, 0
    for t in range(n):
        if np.isnan(box[t, 0]):
            continue
        xy = np.array([(box[t, 0] + box[t, 2]) / 2, (box[t, 1] + box[t, 3]) / 2])
        if last is not None and np.hypot(*(xy - last)) > min(80.0 * (t - last_t), 300.0):
            rejects += 1
            if reset_after is None or rejects < reset_after:
                box[t] = np.nan
                continue
        last, last_t, rejects = xy, t, 0
    return pd.DataFrame(box).interpolate(limit_area="inside").bfill().ffill().to_numpy()


def cluster_teams(colors, tracks, n_init):
    """선수가 가장 많은 프레임에서 두 팀 색을 배우고, 이후 색 표본마다 팀 번호를 매깁니다."""
    from sklearn.cluster import KMeans

    by_frame = {}
    for samples in colors.values():
        for f, *bgr in samples:
            if f < n_init:
                by_frame.setdefault(int(f), []).append(bgr)
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(max(by_frame.values(), key=len))
    kit = kit_team_ids(dict(enumerate(km.cluster_centers_)))
    return {p: [kit[int(k)] for k in km.predict([s[1:] for s in v])] for p, v in colors.items()}


def nearest_foot_line(players, ball_box, max_distance=70.0, depth_scale=2.0):
    """시도한 거리 규칙: 발 선분까지의 거리. 세로 방향은 압축돼 보이므로 depth_scale배로 셉니다."""
    if np.isnan(ball_box).any():
        return None
    cx, cy = (ball_box[0] + ball_box[2]) / 2, (ball_box[1] + ball_box[3]) / 2
    dist = {i: np.hypot(max(b[0] - cx, 0.0, cx - b[2]), depth_scale * (b[3] - cy)) for i, b in players.items()}
    best = min(dist, key=dist.get, default=None)
    return best if best is not None and dist[best] < max_distance else None


def predict(features, model, n_init):
    tracks = features["tracks"][model]
    # main.py와 같은 조건: 신뢰도 0.1 이상 후보만 씁니다
    balls = [b[b[:, 4] >= 0.1] for b in features["balls"][model]]
    votes = cluster_teams(features["colors"][model], tracks, n_init)
    first, major = {p: v[0] for p, v in votes.items()}, vote_teams(votes)
    cam, cuts = features["cam"], features["cut"]
    path = select_ball_path(balls, cam, cuts)
    moving = select_ball_path(balls, cam, cuts, BallPathConfig(static_penalty=3.0))
    return {
        "1_original": judge_possession(tracks, top1_ball(balls, reset_after=None), first),
        "2_filter_reset": judge_possession(tracks, top1_ball(balls), first),
        "3_team_vote": judge_possession(tracks, top1_ball(balls), major),
        "4_ball_path": judge_possession(tracks, path, major, cuts=cuts),
        # 아래 두 가지는 시도했지만 채택하지 않았습니다
        "5_static_ball": judge_possession(tracks, moving, major, cuts=cuts),
        "6_foot_line": judge_possession(tracks, moving, major, cuts=cuts, nearest=nearest_foot_line),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", help="탐지 특징 pickle (본인이 만든 파일만 여세요)")
    ap.add_argument("--save", action="store_true", help="예측을 data/possession_predictions.json에 저장")
    args = ap.parse_args()
    labels = json.loads(LABELS.read_text(encoding="utf-8"))

    if args.features:
        with open(args.features, "rb") as f:
            features = pickle.load(f)
        fps = float(features["fps"])
        preds = {m: predict(features, m, int(35 * fps)) for m in features["tracks"]}
        if args.save:
            # 정답이 있는 구간까지만 저장합니다
            end = int(max(e for _, e, _ in labels["dev"] + labels["test"]) * fps)
            preds = {m: {k: v[:end] for k, v in r.items()} for m, r in preds.items()}
            data = {"fps": fps, "runs": {m: {k: rle(v) for k, v in r.items()} for m, r in preds.items()}}
            PREDICTIONS.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    else:
        data = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
        fps = data["fps"]
        preds = {m: {k: unrle(v) for k, v in r.items()} for m, r in data["runs"].items()}

    for split in ("dev", "test"):
        if not labels[split]:
            print(f"\n[{split}] 정답 없음")
            continue
        gt = build_labels(labels[split], len(next(iter(next(iter(preds.values())).values()))), fps)
        kor = 100.0 * (gt[gt > 0] == 1).mean()
        print(f"\n[{split}] 한 팀만 계속 답할 때의 정확도: {max(kor, 100 - kor):.1f}")
        print(f"[{split}]  조건 | 전체 정확도 | 판정 구간 정확도 | 미판정 | 정답/유효 | 예전 채점 방식")
        for model, runs in preds.items():
            for name, p in runs.items():
                gt = build_labels(labels[split], len(p), fps)
                s = score_possession(p, gt)
                old, flipped = accuracy_ceiling_by_label_flip(p, gt)
                print(
                    f"{model:18s} {name:16s} | {s['accuracy_all']:5.1f} | {s['accuracy_judged']:5.1f} | "
                    f"{s['unjudged_rate']:5.1f} | {s['correct']}/{s['valid']} | "
                    f"{old['accuracy_all']:.1f}{' (팀 뒤바뀜)' if flipped else ''}"
                )


if __name__ == "__main__":
    main()
