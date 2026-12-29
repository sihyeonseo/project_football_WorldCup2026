import argparse
import os
import numpy as np

from utils import read_video, get_video_fps, save_video
from trackers import Tracker
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner, smooth_team_ball_control
from camera_movement_estimator import CameraMovementEstimator
from possession import BallPathConfig, judge_possession, select_ball_path, vote_teams
from possession.scene import SceneReader


def parse_args():
    parser = argparse.ArgumentParser(description="Football Video Analytics Pipeline (YOLO26m + ByteTrack)")
    parser.add_argument("--input", default="input_videos/clip_0127_0131.mp4", help="입력 중계 영상 경로")
    parser.add_argument("--output", default="output_videos/clip_0127_0131_output.avi", help="출력 영상 경로")
    parser.add_argument("--model", default="models/best.pt", help="YOLO 가중치 경로")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO 추론 해상도 (640 또는 1280)")
    parser.add_argument("--ball-method", choices=["path", "linear", "kalman"], default="path",
                        help="path: 후보 전체에서 경로 선택, linear/kalman: 신뢰도 1위만 쓰는 예전 방식")
    parser.add_argument("--vote-every", type=int, default=8, help="팀 다수결에 쓸 색 표본 간격(프레임)")
    parser.add_argument("--max-gap-limit", type=int, default=15, help="선형 보간 최대 연속 프레임 제한")
    parser.add_argument("--use-bfill", action="store_true", help="초반 공 결측 구간 bfill 역복사 활성화")
    parser.add_argument("--smooth-sec", type=float, default=0.0, help="팀 점유율 최빈값 스무딩 윈도우(초)")
    parser.add_argument("--causal-smooth", action="store_true", help="과거 프레임만 사용하는 인과 스무딩")
    parser.add_argument("--stub-dir", default="stubs", help="트랙/카메라 이동량 캐시 디렉터리")
    parser.add_argument("--no-stub", action="store_true", help="캐시(stub) 미사용")
    return parser.parse_args()


def main():
    args = parse_args()
    video_name = os.path.splitext(os.path.basename(args.input))[0]
    track_stub = None if args.no_stub else os.path.join(args.stub_dir, f"{video_name}_track_stubs.pkl")
    cam_stub = None if args.no_stub else os.path.join(args.stub_dir, f"{video_name}_camera_movement_stub.pkl")

    # 1. 영상 로드 및 원본 FPS 보존
    fps = get_video_fps(args.input)
    video_frames = read_video(args.input)
    if not video_frames:
        raise FileNotFoundError(f"영상을 읽지 못했습니다: {args.input}")

    # 2. 객체 탐지 및 추적 (YOLO26m + ByteTrack)
    tracker = Tracker(args.model, imgsz=args.imgsz)
    tracks = tracker.get_object_tracks(
        video_frames,
        read_from_stub=not args.no_stub,
        stub_path=track_stub,
    )

    ball_candidates = tracks.pop("ball_candidates", None)
    if args.ball_method == "path" and ball_candidates is None:
        raise SystemExit("이 캐시에는 공 후보가 없습니다. --no-stub으로 다시 탐지하세요.")

    # 3. 카메라 이동량 추정 및 좌표 보정
    camera_movement_estimator = CameraMovementEstimator(video_frames[0])
    camera_movement_per_frame = camera_movement_estimator.get_camera_movement(
        video_frames,
        read_from_stub=not args.no_stub,
        stub_path=cam_stub,
    )
    camera_movement_estimator.adjust_positions_to_tracks(tracks, camera_movement_per_frame)

    # 4. 공 궤적 이상치 제거 및 결측 복원
    cuts = None
    if args.ball_method == "path":
        reader = SceneReader()
        scene = [
            reader.read(frame, [p["bbox"] for p in tracks["players"][i].values()], ball_candidates[i])
            for i, frame in enumerate(video_frames)
        ]
        camera, cuts, pitch = zip(*scene)
        k = video_frames[0].shape[1] / 1280  # 기준값은 1280px 폭에서 정했습니다
        path = select_ball_path(
            ball_candidates, camera, cuts, pitch, BallPathConfig(off_pitch_margin=15 * k, speed_scale=25 * k)
        )
        tracks["ball"] = [{} if np.isnan(b).any() else {1: {"bbox": b.tolist()}} for b in path]
    elif args.ball_method == "kalman":
        tracks["ball"] = tracker.kalman_filter_ball_position(tracks["ball"])
    else:
        tracks["ball"] = tracker.interpolate_ball_position(
            tracks["ball"],
            max_gap_limit=args.max_gap_limit,
            use_bfill=args.use_bfill,
        )

    # 5. 비지도 팀 분류 (최다 선수 탐지 프레임에서 K-Means 초기화)
    team_assigner = TeamAssigner()
    init_frame = max(range(len(tracks["players"])), key=lambda i: len(tracks["players"][i]))
    team_assigner.assign_team_color(video_frames[init_frame], tracks["players"][init_frame])

    # 첫 프레임 한 번이 아니라 여러 프레임의 다수결로 선수 팀을 정합니다
    votes = {}
    for frame_num, player_track in enumerate(tracks["players"]):
        for player_id, track in player_track.items():
            if player_id not in votes or frame_num % args.vote_every == 0:
                votes.setdefault(player_id, []).append(
                    team_assigner.predict_team(video_frames[frame_num], track["bbox"])
                )
    teams = vote_teams(votes)
    for player_track in tracks["players"]:
        for player_id, track in player_track.items():
            track["team"] = teams[player_id]
            track["team_color"] = team_assigner.team_colors[teams[player_id]]

    # 6. 팀 점유 판정
    max_distance = 70.0 * video_frames[0].shape[1] / 1280
    player_assigner = PlayerBallAssigner(max_distance)
    ball_boxes = [f.get(1, {}).get("bbox", [np.nan] * 4) for f in tracks["ball"]]
    for frame_num, player_track in enumerate(tracks["players"]):
        assigned_player = player_assigner.assign_ball_to_player(player_track, ball_boxes[frame_num])
        if assigned_player != -1:
            player_track[assigned_player]["has_ball"] = True
    team_ball_control = judge_possession(
        [{i: p["bbox"] for i, p in f.items()} for f in tracks["players"]], ball_boxes, teams, max_distance, cuts
    )
    if args.smooth_sec > 0:
        team_ball_control = smooth_team_ball_control(
            team_ball_control, fps=fps, window_sec=args.smooth_sec, causal=args.causal_smooth
        )

    # 7. 시각화 및 원본 FPS 유지 저장
    output_video_frames = tracker.draw_annotations(video_frames, tracks, team_ball_control)
    output_video_frames = camera_movement_estimator.draw_camera_movement(
        output_video_frames, camera_movement_per_frame
    )
    save_video(output_video_frames, args.output, fps=fps)
    print(f"Saved {len(output_video_frames)} frames at {fps:.2f} FPS -> {args.output}")


if __name__ == "__main__":
    main()
