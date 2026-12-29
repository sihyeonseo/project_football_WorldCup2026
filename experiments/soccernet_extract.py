"""
SoccerNet-Tracking 2023에서 일부 경기 장면만 읽어 탐지 결과를 저장합니다. (GPU 필요)

- 압축 파일 전체를 받지 않고, 고른 장면이 들어 있는 부분만 읽습니다.
- 영상 프레임은 저장하지 않습니다. 상자 좌표, 유니폼 색, 카메라 이동량만 남깁니다.

    python experiments/soccernet_extract.py --out DIR --v26 best.pt --v5 best_yolov5m_backup.pt
"""
import argparse
import pickle
import struct
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

URL = "https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023/resolve/main/{}.zip"
W, H = 1280, 720
COLOR_EVERY = 12


def fetch(url, start, end, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "python"})
            with urllib.request.urlopen(req, timeout=300) as r:
                if r.status != 206:
                    raise OSError(f"부분 읽기를 지원하지 않는 응답: {r.status}")
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except OSError as e:
            print("다시 시도", k + 1, e, flush=True)
        time.sleep(3 * (k + 1))
    raise OSError("내려받기 실패")


def remote_size(url):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "python"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Range"].split("/")[1])


def parse_directory(cd):
    """ZIP 중앙 목록 -> [(이름, 압축 방식, 압축 크기, 시작 위치)]"""
    out, p = [], 0
    while cd[p : p + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", cd[p + 10 : p + 12])[0]
        csize, usize, nl, xl, cl = struct.unpack("<IIHHH", cd[p + 20 : p + 34])
        offset = struct.unpack("<I", cd[p + 42 : p + 46])[0]
        name = cd[p + 46 : p + 46 + nl].decode()
        extra = cd[p + 46 + nl : p + 46 + nl + xl]
        q = 0
        while q + 4 <= len(extra):  # 4GB가 넘는 위치는 ZIP64 추가 정보에 있습니다
            tag, size = struct.unpack("<HH", extra[q : q + 4])
            if tag == 1:
                vals = list(struct.unpack(f"<{size // 8}Q", extra[q + 4 : q + 4 + size // 8 * 8]))
                if usize == 0xFFFFFFFF:
                    vals.pop(0)
                if csize == 0xFFFFFFFF:
                    csize = vals.pop(0)
                if offset == 0xFFFFFFFF:
                    offset = vals.pop(0)
            q += 4 + size
        out.append((name, method, csize, offset))
        p += 46 + nl + xl + cl
    return out


def read_directory(url):
    size = remote_size(url)
    tail = fetch(url, max(0, size - 200000), size - 1)
    i = tail.rfind(b"PK\x06\x06")
    if i >= 0:
        cd_size, cd_off = struct.unpack("<QQ", tail[i + 40 : i + 56])
    else:
        i = tail.rfind(b"PK\x05\x06")
        cd_size, cd_off = struct.unpack("<II", tail[i + 12 : i + 20])
    return parse_directory(fetch(url, cd_off, cd_off + cd_size - 1)), cd_off


def unpack(blob, base, members):
    out = {}
    for name, method, csize, offset in members:
        p = offset - base
        if blob[p : p + 4] != b"PK\x03\x04":
            raise ValueError(f"잘못된 위치: {name}")
        nl, xl = struct.unpack("<HH", blob[p + 26 : p + 30])
        raw = blob[p + 30 + nl + xl : p + 30 + nl + xl + csize]
        out[name] = zlib.decompress(raw, -15) if method == 8 else raw
    return out


def read_clip(url, directory, cd_off, clip):
    """한 장면의 이미지와 정답만 메모리로 읽습니다. {장면 안 경로: 내용}"""
    inside = [m for m in directory if f"/{clip}/" in m[0] and not m[0].endswith("/")]
    want = [m for m in inside if "/det/" not in m[0]]
    starts = sorted(m[3] for m in directory)
    first, last = min(m[3] for m in want), max(m[3] for m in want)
    end = next((s for s in starts if s > last), cd_off)
    chunks = list(range(first, end, 32 << 20))
    with ThreadPoolExecutor(4) as ex:
        blob = b"".join(ex.map(lambda s: fetch(url, s, min(end, s + (32 << 20)) - 1), chunks))
    files = unpack(blob, first, want)
    return {k.split(f"/{clip}/", 1)[1]: v for k, v in files.items()}


def parse_ini(text):
    pairs = (line.split("=", 1) for line in text.splitlines() if "=" in line)
    return {k.strip(): v.strip() for k, v in pairs}


def iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda c: (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])  # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def main():
    import cv2
    from ultralytics import YOLO

    from possession.scene import SceneReader
    from team_assigner import TeamAssigner

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--v26", required=True)
    ap.add_argument("--v5", required=True)
    ap.add_argument("--dev", type=int, default=12, help="조정에 쓸 장면 수 (train에서 같은 간격으로)")
    ap.add_argument("--test", type=int, default=20, help="마지막에 한 번만 잴 장면 수 (test에서 같은 간격으로)")
    args = ap.parse_args()
    models = {"yolo26m_1280": (YOLO(args.v26), 1280), "yolov5m_640": (YOLO(args.v5), 640)}
    colorer = TeamAssigner()

    def detect(model, frames, size):
        out = []
        for i in range(0, len(frames), 16):
            for r in model.predict(frames[i : i + 16], conf=0.05, imgsz=size, verbose=False):
                b = r.boxes
                cols = [b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]]
                out.append(np.concatenate(cols, 1).astype("float32"))
        return out

    for split, count in (("train", args.dev), ("test", args.test)):
        url = URL.format(split)
        directory, cd_off = read_directory(url)
        clips = sorted({m[0].split("/")[1] for m in directory if "/SNMOT-" in m[0]})
        picked = [clips[int(i)] for i in np.linspace(0, len(clips) - 1, count)]
        print(split, len(clips), "중", picked, flush=True)
        for clip in picked:
            dst = Path(args.out) / split / f"{clip}.pkl"
            if dst.exists():
                continue
            t0 = time.time()
            files = read_clip(url, directory, cd_off, clip)
            t1 = time.time()
            names = sorted(k for k in files if k.startswith("img1/"))

            def decode(k):
                im = cv2.imdecode(np.frombuffer(files.pop(k), "uint8"), cv2.IMREAD_COLOR)
                return cv2.resize(im, (W, H)), im.shape[1]

            with ThreadPoolExecutor(4) as ex:
                decoded = list(ex.map(decode, names))
            frames, scale = [d[0] for d in decoded], W / decoded[0][1]
            dets = {k: detect(m, frames, size) for k, (m, size) in models.items()}
            t2 = time.time()

            reader, cam, cut = SceneReader(), [], []
            names26 = models["yolo26m_1280"][0].names
            colors = {k: {} for k in dets}
            for t, im in enumerate(frames):
                d = dets["yolo26m_1280"][t]
                people = d[(d[:, 4] >= 0.1) & np.isin(d[:, 5], [k for k, v in names26.items() if v != "ball"])]
                move, is_cut = reader.read(im, people[:, :4])
                cam.append(move)
                cut.append(is_cut)
                if t % COLOR_EVERY:
                    continue
                for k, (m, _) in models.items():
                    d, ref = dets[k][t], dets["yolo26m_1280"][t]
                    c = np.full((len(d), 3), np.nan, "float32")
                    same = iou(d[:, :4], ref[:, :4]) if k != "yolo26m_1280" and len(d) and len(ref) else None
                    for j in np.where((d[:, 4] >= 0.1) & np.isin(d[:, 5], [a for a, v in m.names.items() if v in ("player", "goalkeeper")]))[0]:
                        if same is not None and same[j].max() > 0.7 and not np.isnan(colors["yolo26m_1280"][t][same[j].argmax(), 0]):
                            c[j] = colors["yolo26m_1280"][t][same[j].argmax()]
                        else:
                            c[j] = np.ravel(colorer.get_player_color(im, d[j, :4]))
                    colors[k][t] = c
            gt = np.loadtxt(files["gt/gt.txt"].decode().splitlines(), delimiter=",", ndmin=2)[:, :6]
            gt[:, 2:6] *= scale
            data = {
                "clip": clip, "split": split, "fps": float(parse_ini(files["seqinfo.ini"].decode()).get("frameRate", 25)),
                "names": {k: dict(m.names) for k, (m, _) in models.items()}, "dets": dets, "colors": colors,
                "cam": np.array(cam), "cut": np.array(cut), "gt": gt, "info": parse_ini(files["gameinfo.ini"].decode()),
            }
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(data))
            tmp.rename(dst)
            print(f"{split} {clip}: {len(frames)}프레임, 읽기 {t1 - t0:.0f}초, 탐지 {t2 - t1:.0f}초, 색 {time.time() - t2:.0f}초", flush=True)
    print("=== SoccerNet 추출 끝 ===")


if __name__ == "__main__":
    main()
