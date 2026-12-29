"""화면에서 읽는 단서: 카메라 이동, 장면 전환, 공 후보가 경기장 안에 있는지."""
import cv2
import numpy as np

SMALL = (320, 180)


class SceneReader:
    """프레임을 순서대로 넣으면 (화면 이동량, 장면 전환 여부, 후보별 경기장 경계 거리)를 돌려줍니다."""

    def __init__(self, cut_threshold=0.6):
        self.cut_threshold = cut_threshold
        self._gray = self._hist = None
        self._players = []

    def read(self, frame, player_boxes, ball_candidates):
        h, w = frame.shape[:2]
        sx, sy = w / SMALL[0], h / SMALL[1]
        small = cv2.resize(frame, SMALL)
        gray, hsv = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        move, cut = np.zeros(2), False
        if self._gray is not None:
            cut = cv2.compareHist(self._hist, hist, cv2.HISTCMP_CORREL) < self.cut_threshold
            move = self._motion(gray) * (sx, sy)
        self._gray, self._hist = gray, hist
        self._players = [(b[0] / sx, b[1] / sy, b[2] / sx, b[3] / sy) for b in player_boxes]
        return move, bool(cut), self._pitch_distance(hsv, ball_candidates, sx, sy)

    def _motion(self, gray):
        mask = np.full(gray.shape, 255, np.uint8)
        for x1, y1, x2, y2 in self._players:  # 선수 움직임은 카메라 이동 계산에서 뺍니다
            mask[max(0, int(y1) - 2) : int(y2) + 2, max(0, int(x1) - 2) : int(x2) + 2] = 0
        points = cv2.goodFeaturesToTrack(self._gray, 150, 0.01, 6, mask=mask)
        if points is None:
            return np.zeros(2)
        moved, status, _ = cv2.calcOpticalFlowPyrLK(self._gray, gray, points, None)
        ok = status.ravel() == 1
        return np.median((moved - points).reshape(-1, 2)[ok], axis=0) if ok.sum() > 5 else np.zeros(2)

    @staticmethod
    def _pitch_distance(hsv, candidates, sx, sy):
        if not len(candidates):
            return np.zeros(0)
        green = cv2.inRange(hsv, (30, 40, 40), (90, 255, 255))
        green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return np.full(len(candidates), -999.0)
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        return np.array(
            [
                cv2.pointPolygonTest(hull, (float((c[0] + c[2]) / 2 / sx), float((c[1] + c[3]) / 2 / sy)), True) * sx
                for c in candidates
            ]
        )
