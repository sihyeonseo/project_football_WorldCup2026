"""
SoccerNet 장면으로 추적과 점유 판정을 평가합니다. (GPU 불필요)

- train 장면: 설정을 고를 때만 씁니다.  test 장면: 설정을 정한 뒤 한 번만 잽니다.
- 점유 기준값: 사람이 단 선수와 공 상자에 이 저장소의 점유 규칙(가장 가까운 선수, 70px)을 적용한 값입니다.
  즉 "탐지와 추적이 완벽했다면 나왔을 판정"과의 일치율이며, 사람이 직접 단 점유 정답은 아닙니다.

    python experiments/soccernet_eval.py --dir DIR --split train
"""
import argparse
import json
import pickle
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from eval_possession import top1_ball  # noqa: E402
from soccernet_extract import iou  # noqa: E402

from possession import BallPathConfig, judge_possession, nearest_player, select_ball_path, vote_teams  # noqa: E402

BASE_FPS = 59.94  # 공 경로 기본값을 정한 영상의 FPS


def read_truth(clip):
    """정답 상자 -> 프레임별 선수 {ID: 상자}, 팀 {ID: 1(왼쪽)/2(오른쪽)}, 공 상자"""
    roles = {}
    for key, value in clip["info"].items():
        if key.lower().startswith("trackletid_"):
            roles[int(key.split("_")[1])] = value.lower()
    teams = {i: 1 if "left" in r else 2 for i, r in roles.items() if ("player" in r or "goalkeeper" in r) and ("left" in r or "right" in r)}
    balls = {i for i, r in roles.items() if r.startswith("ball")}
    n = len(clip["cam"])
    players, ball = [{} for _ in range(n)], np.full((n, 4), np.nan)
    for f, i, x, y, w, h in clip["gt"]:
        t, i, box = int(f) - 1, int(i), [x, y, x + w, y + h]
        if t >= n:
            continue
        if i in teams:
            players[t][i] = box
        elif i in balls:
            ball[t] = box
    return players, teams, ball


def track(clip, model, camera=False, **kw):
    """ByteTrack. camera=True면 카메라가 움직인 만큼 상자를 되돌린 좌표에서 이어 붙입니다."""
    import supervision as sv

    names = {v: k for k, v in clip["names"][model].items()}
    offset = np.cumsum(clip["cam"], axis=0) if camera else np.zeros((len(clip["cam"]), 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bt = sv.ByteTrack(**kw)
    out = []
    for t, d in enumerate(clip["dets"][model]):
        idx = np.where(d[:, 4] >= 0.1)[0]
        cls = d[idx, 5].astype(int)
        cls[cls == names["goalkeeper"]] = names["player"]
        shift = np.tile(offset[t], 2)
        det = sv.Detections(xyxy=d[idx, :4] - shift, confidence=d[idx, 4], class_id=cls, data={"row": idx})
        r = bt.update_with_detections(det)
        keep = r.class_id == names["player"]
        out.append({int(i): (d[row, :4], int(row)) for i, row in zip(r.tracker_id[keep], r.data["row"][keep])} if len(r) else {})
    return out


def team_votes(clip, model, tracks):
    from sklearn.cluster import KMeans

    colors = clip["colors"][model]
    by_frame = {t: [colors[t][row] for _, row in tracks[t].values() if not np.isnan(colors[t][row, 0])] for t in colors}
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(np.array(max(by_frame.values(), key=len), float))
    votes = defaultdict(list)
    for t in sorted(colors):
        for i, (_, row) in tracks[t].items():
            if not np.isnan(colors[t][row, 0]):
                votes[i].append(int(km.predict(colors[t][row].astype(float)[None])[0]))
    return votes


def name_teams(tracks, teams, gt_players, gt_teams):
    """군집 번호를 왼쪽/오른쪽 팀에 연결합니다. 점유 점수가 아니라 선수 상자가 겹치는 정답 팀으로만 정합니다."""
    count, right = Counter(), 0
    for t in range(0, len(tracks), 5):
        ids, gids = list(tracks[t]), list(gt_players[t])
        if ids and gids:
            m = iou(np.array([tracks[t][i][0] for i in ids]), np.array([gt_players[t][g] for g in gids]))
            for a, i in enumerate(ids):
                if m[a].max() >= 0.5 and i in teams:
                    count[teams[i], gt_teams[gids[int(m[a].argmax())]]] += 1
    straight, crossed = count[0, 1] + count[1, 2], count[0, 2] + count[1, 1]
    right, link = max(straight, crossed), ({0: 1, 1: 2} if straight >= crossed else {0: 2, 1: 1})
    return {i: link[v] for i, v in teams.items()}, right, straight + crossed


def tracking_data(tracks, gt_players):
    """TrackEval 입력 형식"""
    gid, tid = {}, {}
    data = defaultdict(list)
    for tr, gt in zip(tracks, gt_players):
        g, p = [gid.setdefault(i, len(gid)) for i in gt], [tid.setdefault(i, len(tid)) for i in tr]
        data["gt_ids"].append(np.array(g, int))
        data["tracker_ids"].append(np.array(p, int))
        a = np.array(list(gt.values()), float).reshape(-1, 4)
        b = np.array([v[0] for v in tr.values()], float).reshape(-1, 4)
        data["similarity_scores"].append(iou(a, b))
    return dict(
        data, num_timesteps=len(tracks), num_gt_ids=len(gid), num_tracker_ids=len(tid),
        num_gt_dets=sum(map(len, data["gt_ids"])), num_tracker_dets=sum(map(len, data["tracker_ids"])),
    )


def tracking_scores(per_clip):
    for name, kind in (("float", float), ("int", int), ("bool", bool)):
        if name not in np.__dict__:
            setattr(np, name, kind)  # TrackEval이 예전 numpy 이름을 씁니다
    from trackeval.metrics import CLEAR, HOTA, Identity

    quiet = {"PRINT_CONFIG": False}
    out = {}
    for metric in (HOTA(), CLEAR(quiet), Identity(quiet)):
        seqs = {c: metric.eval_sequence(d) for c, d in per_clip.items()}
        total = metric.combine_sequences(seqs)
        for k in ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "Frag"):
            if k in total:
                v = float(np.mean(total[k]))
                out[k] = int(v) if k in ("IDSW", "Frag") else round(100 * v, 1)
    return out


def ball_path(clip, model, **kw):
    k = BASE_FPS / clip["fps"]
    names = {v: a for a, v in clip["names"][model].items()}
    balls = [d[(d[:, 5] == names["ball"]) & (d[:, 4] >= 0.1), :5] for d in clip["dets"][model]]
    cfg = dict(speed_scale=25 * k, max_gap=round(30 / k), fill_gap=round(30 / k), static_window=round(45 / k))
    cfg.update(kw)
    return balls, select_ball_path(balls, clip["cam"], clip["cut"], BallPathConfig(**cfg))


def ball_ap(clips, model, dist=10.0):
    """공 AP. 공이 아주 작아 IoU 대신 중심 거리 10px(1280px 폭) 안이면 맞은 것으로 봅니다."""
    rows, total = [], 0
    for c in clips:
        _, _, ball = c["truth"]
        names = {v: a for a, v in c["names"][model].items()}
        for t, d in enumerate(c["dets"][model]):
            b = d[d[:, 5] == names["ball"]]
            has = not np.isnan(ball[t, 0])
            total += has
            b = b[np.argsort(-b[:, 4])]
            hit = False
            for x in b:
                ok = has and not hit and np.hypot((x[0] + x[2] - ball[t, 0] - ball[t, 2]) / 2, (x[1] + x[3] - ball[t, 1] - ball[t, 3]) / 2) <= dist
                hit |= ok
                rows.append((x[4], ok))
    rows.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in rows])
    rec, prec = tp / total, tp / np.arange(1, len(rows) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return round(100 * float(np.sum(np.diff(np.r_[0, rec]) * prec)), 1), round(100 * float(rec[-1]), 1)


def evaluate(clips, model, track_kw=None, ball="path", ball_kw=None, distance=70.0, oracle=()):
    """설정 하나를 모든 장면에 적용합니다."""
    result, per_track = {}, {}
    for c in clips:
        gt_players, gt_teams, gt_ball = c["truth"]
        near = [nearest_player(p, b) for p, b in zip(gt_players, gt_ball)]
        ref = np.array([gt_teams[i] if i is not None else 0 for i in near])
        key = (model, json.dumps(track_kw or {}, sort_keys=True))
        if key not in c["cache"]:
            tr = track(c, model, **(track_kw or {}))
            teams, right, seen = name_teams(tr, vote_teams(team_votes(c, model, tr)), gt_players, gt_teams)
            c["cache"][key] = tr, teams, right, seen
        tr, teams, right, seen = c["cache"][key]
        balls, path = ball_path(c, model, **(ball_kw or {}))
        boxes, cuts = path, c["cut"]
        if ball == "top1":
            boxes, cuts = top1_ball(balls), None
        if "ball" in oracle:
            boxes = gt_ball
        players = [{i: v[0] for i, v in f.items()} for f in tr]
        if "players" in oracle:
            players, teams = gt_players, gt_teams
        pred = judge_possession(players, boxes, teams, distance, cuts=cuts)
        v, known = ref > 0, ~np.isnan(gt_ball[:, 0])
        with np.errstate(invalid="ignore"):
            err = np.hypot((boxes[:, 0] + boxes[:, 2] - gt_ball[:, 0] - gt_ball[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3] - gt_ball[:, 1] - gt_ball[:, 3]) / 2)
        result[c["clip"]] = dict(ok=int((pred == ref)[v].sum()), n=int(v.sum()), left=int((ref[v] == 1).sum()),
                                 ball_ok=int((err[known] <= 20).sum()), ball_n=int(known.sum()), team_ok=right, team_n=seen)
        per_track[c["clip"]] = tr
    s = {k: sum(r[k] for r in result.values()) for k in next(iter(result.values()))}
    summary = dict(possession=round(100 * s["ok"] / s["n"], 1), ball_within_20px=round(100 * s["ball_ok"] / s["ball_n"], 1),
                   team=round(100 * s["team_ok"] / s["team_n"], 1), frames=s["n"])
    return summary, result, per_track


def compare(a, b, seed=0):
    """두 설정의 정확도 차이(%p)와 95% 구간. 장면 단위로 다시 뽑습니다."""
    keys, rng = sorted(a), np.random.default_rng(seed)
    A, B, N = (np.array([r[k][f] for k in keys], float) for r, f in ((a, "ok"), (b, "ok"), (a, "n")))
    pick = rng.integers(0, len(keys), (5000, len(keys)))
    d = 100 * (B[pick].sum(1) - A[pick].sum(1)) / N[pick].sum(1)
    return round(100 * (B.sum() - A.sum()) / N.sum(), 1), [round(x, 1) for x in np.percentile(d, [2.5, 97.5])]


def load(folder, split):
    clips = []
    for p in sorted(Path(folder, split).glob("*.pkl")):
        c = pickle.loads(p.read_bytes())  # 본인이 만든 파일만 여세요
        c["truth"], c["cache"] = read_truth(c), {}
        clips.append(c)
    return clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--split", default="train")
    args = ap.parse_args()
    clips = load(args.dir, args.split)
    players, teams, ball = clips[0]["truth"]
    print("장면", len(clips), "| 예시 정보", [v for k, v in clips[0]["info"].items() if k.lower().startswith("trackletid")][:4])
    print("선수/프레임", round(np.mean([len(p) for p in players]), 1), "공 있는 프레임 %", round(100 * np.mean(~np.isnan(ball[:, 0])), 1))
    runs = {}
    for m in ("yolov5m_640", "yolo26m_1280"):
        print(m, "공 AP, 최대 재현율:", ball_ap(clips, m))
        for name, kw in (("top1", dict(ball="top1")), ("path", {}), ("path+정답 공", dict(oracle=("ball",))), ("path+정답 선수", dict(oracle=("players",)))):
            s, runs[m, name], tr = evaluate(clips, m, **kw)
            print(m, name, s, flush=True)
        for name, kw in (("기본", {}), ("카메라 보정", dict(camera=True))):
            _, _, tr = evaluate(clips, m, track_kw=kw)
            data = {c["clip"]: tracking_data(tr[c["clip"]], c["truth"][0]) for c in clips}
            print(m, "추적", name, tracking_scores(data), flush=True)
    left = sum(r["left"] for r in runs["yolo26m_1280", "path"].values()) / sum(r["n"] for r in runs["yolo26m_1280", "path"].values())
    print("한 팀만 답할 때", round(100 * max(left, 1 - left), 1))
    print("YOLO26m - YOLOv5m (path)", compare(runs["yolov5m_640", "path"], runs["yolo26m_1280", "path"]))
    print("장면별", {k: [round(100 * runs[m, "path"][k]["ok"] / max(1, runs[m, "path"][k]["n"])) for m in ("yolov5m_640", "yolo26m_1280")] for k in runs["yolo26m_1280", "path"]})


if __name__ == "__main__":
    main()
