"""
PyTorch와 TensorRT(FP16)의 속도와 정확도 비교. (NVIDIA GPU 필요)

모두 같은 조건으로 잽니다: 배치 1, 정사각 입력, 같은 55장.
속도는 model.val()의 추론 시간이며, 화면 읽기와 추적 시간은 포함하지 않습니다.

    python experiments/bench_tensorrt.py --data data.yaml --v26 best.pt --out result.json
"""
import argparse
import json
import shutil
from pathlib import Path


def measure(path, data, size, half):
    import torch
    from ultralytics import YOLO

    model = YOLO(str(path), task="detect")
    kw = dict(data=data, imgsz=size, batch=1, rect=False, half=half, plots=False, verbose=False)
    model.val(**kw)  # 준비 운동
    runs = [model.val(**kw) for _ in range(3)]
    ms = sorted(r.speed["inference"] for r in runs)[1]
    box, names = runs[0].box, {v: k for k, v in runs[0].names.items()}
    ap = dict(zip(box.ap_class_index.tolist(), box.ap50.tolist()))
    torch.cuda.empty_cache()
    return {
        "mAP50": round(float(box.map50), 3), "mAP50_95": round(float(box.map), 3),
        "ball_AP50": round(ap.get(names["ball"], 0.0), 3), "player_AP50": round(ap.get(names["player"], 0.0), 3),
        "ms": round(ms, 1), "fps": round(1000 / ms, 1),
    }


def main():
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--v26", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1280, 960, 640])
    args = ap.parse_args()
    rows = []

    def add(name, size, path, half):
        try:
            row = {"runtime": name, "imgsz": size, **measure(path, args.data, size, half)}
        except Exception as e:  # 한 조건이 실패해도 나머지는 잽니다
            row = {"runtime": name, "imgsz": size, "error": repr(e)[:300]}
        rows.append(row)
        print("RESULT", json.dumps(row), flush=True)
        Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")

    for size in args.sizes:
        work = Path(f"/content/trt_{size}")
        work.mkdir(parents=True, exist_ok=True)
        weights = shutil.copy(args.v26, work / "yolo26m.pt")
        add("PyTorch FP32", size, weights, False)
        add("PyTorch FP16", size, weights, True)
        try:
            engine = YOLO(weights).export(format="engine", imgsz=size, quantize=16, device=0)
        except Exception as e:
            print("변환 실패", size, repr(e)[:500], flush=True)
            continue
        add("TensorRT FP16", size, engine, True)
    print("=== 속도 비교 끝 ===")


if __name__ == "__main__":
    main()
