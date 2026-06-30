import time
from collections import Counter
from core.models.plate import DetectedPlate, ConfirmedPlate


class PlateTracker:
    """
    Tracks licence plates across frames using bounding-box IoU.
    Applies multi-frame majority voting so a plate read over N frames
    yields one high-confidence consensus text instead of noisy per-frame OCR.
    """

    def __init__(
        self,
        vote_frames: int = 10,
        iou_threshold: float = 0.3,
        min_conf: float = 0.3,
        max_idle_sec: float = 3.0,
    ):
        self._vote_frames = vote_frames
        self._iou_threshold = iou_threshold
        self._min_conf = min_conf
        self._max_idle_sec = max_idle_sec
        self._tracks: dict[int, dict] = {}
        self._next_id = 0

    # ── Public API ─────────────────────────────────────────────────────────

    def update(self, detections: list[DetectedPlate]) -> list[DetectedPlate]:
        now = time.time()

        for det in detections:
            tid = self._match_or_create(det.bbox, now)
            track = self._tracks[tid]
            track["bbox"] = det.bbox
            track["last_seen"] = now

            if det.text and det.text_conf >= self._min_conf:
                track["readings"].append((det.text, det.text_conf))
                track["readings"] = track["readings"][-self._vote_frames:]

            consensus, best_conf = self._consensus(track["readings"])
            det.text = consensus
            det.text_conf = best_conf
            det.track_id = tid

        self._prune_stale(now)
        return detections

    def get_confirmed_plates(self, min_votes: int = 3) -> list[ConfirmedPlate]:
        results: list[ConfirmedPlate] = []
        for tid, track in self._tracks.items():
            counter = Counter(r[0] for r in track["readings"] if r[0])
            if not counter:
                continue
            text, count = counter.most_common(1)[0]
            if count >= min_votes:
                confs = [r[1] for r in track["readings"] if r[0] == text]
                results.append(ConfirmedPlate(
                    track_id=tid,
                    plate=text,
                    votes=count,
                    confidence=sum(confs) / len(confs),
                    bbox=track["bbox"],
                ))
        return results

    # ── Private helpers ────────────────────────────────────────────────────

    def _match_or_create(self, bbox: list[int], now: float) -> int:
        best_id, best_iou = None, 0.0
        for tid, track in self._tracks.items():
            iou = self._iou(bbox, track["bbox"])
            if iou > best_iou:
                best_iou, best_id = iou, tid

        if best_iou >= self._iou_threshold and best_id is not None:
            return best_id

        tid = self._next_id
        self._next_id += 1
        self._tracks[tid] = {"bbox": bbox, "readings": [], "last_seen": now}
        return tid

    def _prune_stale(self, now: float) -> None:
        stale = [
            tid for tid, t in self._tracks.items()
            if now - t["last_seen"] > self._max_idle_sec
        ]
        for tid in stale:
            del self._tracks[tid]

    def _consensus(self, readings: list[tuple]) -> tuple[str, float]:
        if not readings:
            return "", 0.0
        counter = Counter(r[0] for r in readings if r[0])
        if not counter:
            return "", 0.0
        best_text, count = counter.most_common(1)[0]
        confs = [r[1] for r in readings if r[0] == best_text]
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        vote_boost = min(count / max(len(readings), 1), 1.0)
        return best_text, min(avg_conf * (0.7 + 0.3 * vote_boost), 1.0)

    @staticmethod
    def _iou(a: list[int], b: list[int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / union if union else 0.0
