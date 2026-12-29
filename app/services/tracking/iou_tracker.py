import math
from dataclasses import dataclass, replace

from app.services.detection.base import DetectionResult

_BBox = tuple[float, float, float, float]
_INF_COST = 1_000_000.0


@dataclass
class _Track:
    track_id: int
    class_id: int
    bbox: _BBox
    last_timestamp_seconds: float
    velocity: _BBox = (0.0, 0.0, 0.0, 0.0)
    missed_frames: int = 0


def _iou(a: _BBox, b: _BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _center_distance_ratio(a: _BBox, b: _BBox) -> float:
    """Center displacement normalized by the larger box diagonal."""
    acx, acy = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    bcx, bcy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    distance = math.hypot(acx - bcx, acy - bcy)
    diagonal_a = math.hypot(max(0.0, a[2] - a[0]), max(0.0, a[3] - a[1]))
    diagonal_b = math.hypot(max(0.0, b[2] - b[0]), max(0.0, b[3] - b[1]))
    return distance / max(diagonal_a, diagonal_b, 1.0)


def _linear_sum_assignment(cost_matrix: list[list[float]]) -> list[int]:
    """Return the assigned column for each row of a square cost matrix.

    This is the O(n^3) Hungarian algorithm. Keeping it in pure Python avoids
    adding SciPy or another runtime dependency to the CPU deployment.
    """
    size = len(cost_matrix)
    if size == 0:
        return []
    if any(len(row) != size for row in cost_matrix):
        raise ValueError("cost_matrix must be square")

    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)

    for row in range(1, size + 1):
        p[0] = row
        column0 = 0
        min_values = [math.inf] * (size + 1)
        used = [False] * (size + 1)

        while True:
            used[column0] = True
            row0 = p[column0]
            delta = math.inf
            column1 = 0

            for column in range(1, size + 1):
                if used[column]:
                    continue
                current = (
                    cost_matrix[row0 - 1][column - 1]
                    - u[row0]
                    - v[column]
                )
                if current < min_values[column]:
                    min_values[column] = current
                    way[column] = column0
                if min_values[column] < delta:
                    delta = min_values[column]
                    column1 = column

            for column in range(size + 1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                else:
                    min_values[column] -= delta

            column0 = column1
            if p[column0] == 0:
                break

        while True:
            column1 = way[column0]
            p[column0] = p[column1]
            column0 = column1
            if column0 == 0:
                break

    assignment = [-1] * size
    for column in range(1, size + 1):
        if p[column] != 0:
            assignment[p[column] - 1] = column - 1
    return assignment


class IoUTracker:
    """CPU-only, class-aware tracker with constant-velocity box prediction.

    Tracks are associated globally using Hungarian matching. Matching cost
    combines IoU with normalized center displacement, allowing modest motion
    between sparse replay samples. Class IDs are strictly gated: a track never
    changes class merely because boxes overlap.

    This is geometric tracking, not appearance-based re-identification.
    """

    def __init__(
        self,
        iou_threshold: float = 0.1,
        max_age: int = 2,
        max_age_seconds: float = 3.5,
        max_center_distance: float = 1.5,
        max_match_cost: float = 0.85,
        velocity_smoothing: float = 0.5,
        max_prediction_seconds: float = 2.5,
    ) -> None:
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1")
        if max_age < 0:
            raise ValueError("max_age must be non-negative")
        if max_age_seconds <= 0:
            raise ValueError("max_age_seconds must be positive")
        if max_center_distance <= 0:
            raise ValueError("max_center_distance must be positive")
        if not 0.0 < max_match_cost < 1.0:
            raise ValueError("max_match_cost must be between 0 and 1")
        if not 0.0 <= velocity_smoothing < 1.0:
            raise ValueError("velocity_smoothing must be in [0, 1)")
        if max_prediction_seconds <= 0:
            raise ValueError("max_prediction_seconds must be positive")

        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.max_age_seconds = max_age_seconds
        self.max_center_distance = max_center_distance
        self.max_match_cost = max_match_cost
        self.velocity_smoothing = velocity_smoothing
        self.max_prediction_seconds = max_prediction_seconds
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}
        self._last_timestamp_seconds: float | None = None

    def _resolve_timestamp(self, timestamp_seconds: float | None) -> float:
        if timestamp_seconds is None:
            timestamp = (
                0.0
                if self._last_timestamp_seconds is None
                else self._last_timestamp_seconds + 1.0
            )
        else:
            timestamp = float(timestamp_seconds)
            if not math.isfinite(timestamp):
                raise ValueError("timestamp_seconds must be finite")

        if (
            self._last_timestamp_seconds is not None
            and timestamp < self._last_timestamp_seconds
        ):
            raise ValueError("timestamp_seconds must be monotonic")
        self._last_timestamp_seconds = timestamp
        return timestamp

    def _predict_bbox(self, track: _Track, timestamp: float) -> _BBox:
        elapsed = min(
            max(0.0, timestamp - track.last_timestamp_seconds),
            self.max_prediction_seconds,
        )
        return tuple(
            coordinate + speed * elapsed
            for coordinate, speed in zip(track.bbox, track.velocity)
        )  # type: ignore[return-value]

    def _matching_cost(
        self,
        track: _Track,
        predicted_bbox: _BBox,
        detection: DetectionResult,
    ) -> float | None:
        if track.class_id != detection.class_id:
            return None

        detection_bbox = (
            detection.x1,
            detection.y1,
            detection.x2,
            detection.y2,
        )
        overlap = _iou(predicted_bbox, detection_bbox)
        distance_ratio = _center_distance_ratio(predicted_bbox, detection_bbox)

        # Reject geometrically implausible pairs before global assignment.
        if (
            overlap < self.iou_threshold
            and distance_ratio > self.max_center_distance
        ):
            return None

        normalized_distance = min(
            distance_ratio / self.max_center_distance,
            1.0,
        )
        # IoU is the stronger cue; center displacement provides a motion-aware
        # fallback when consecutive boxes overlap only slightly.
        return 0.65 * (1.0 - overlap) + 0.35 * normalized_distance

    def _assign(
        self,
        track_ids: list[int],
        detections: list[DetectionResult],
        timestamp: float,
    ) -> dict[int, int]:
        track_count = len(track_ids)
        detection_count = len(detections)
        if track_count == 0 or detection_count == 0:
            return {}

        # Add one unmatched slot per track and one unmatched slot per
        # detection. The two-sided penalty lets the solver prefer a valid
        # match only when it is cheaper than leaving both entities unmatched.
        size = track_count + detection_count
        unmatched_cost = 0.45
        costs = [[0.0] * size for _ in range(size)]
        predicted_boxes: dict[int, _BBox] = {}

        for track_row, track_id in enumerate(track_ids):
            track = self._tracks[track_id]
            predicted = self._predict_bbox(track, timestamp)
            predicted_boxes[track_id] = predicted

            for detection_column, detection in enumerate(detections):
                cost = self._matching_cost(track, predicted, detection)
                if cost is None or cost > self.max_match_cost:
                    costs[track_row][detection_column] = _INF_COST
                else:
                    costs[track_row][detection_column] = cost

            for dummy_column in range(detection_count, size):
                costs[track_row][dummy_column] = unmatched_cost

        for dummy_row in range(track_count, size):
            for detection_column in range(detection_count):
                costs[dummy_row][detection_column] = unmatched_cost
            # Dummy-to-dummy assignments have zero cost.

        columns = _linear_sum_assignment(costs)
        assignments: dict[int, int] = {}
        for track_row, detection_column in enumerate(columns[:track_count]):
            if detection_column >= detection_count:
                continue
            if costs[track_row][detection_column] >= _INF_COST:
                continue
            if costs[track_row][detection_column] > self.max_match_cost:
                continue
            assignments[detection_column] = track_ids[track_row]
        return assignments

    def update(
        self,
        detections: list[DetectionResult],
        timestamp_seconds: float | None = None,
    ) -> list[DetectionResult]:
        timestamp = self._resolve_timestamp(timestamp_seconds)

        # Remove tracks that have exceeded either the sampled-frame or
        # source-time retention limit before attempting a new association.
        for track_id, track in list(self._tracks.items()):
            elapsed = timestamp - track.last_timestamp_seconds
            if (
                track.missed_frames > self.max_age
                or elapsed > self.max_age_seconds
            ):
                del self._tracks[track_id]

        track_ids = sorted(self._tracks)
        assignments = self._assign(track_ids, detections, timestamp)
        matched_track_ids = set(assignments.values())

        for track_id in track_ids:
            if track_id in matched_track_ids:
                continue
            track = self._tracks[track_id]
            track.missed_frames += 1
            elapsed = timestamp - track.last_timestamp_seconds
            if (
                track.missed_frames > self.max_age
                or elapsed > self.max_age_seconds
            ):
                del self._tracks[track_id]

        output: list[DetectionResult] = []
        for detection_index, detection in enumerate(detections):
            track_id = assignments.get(detection_index)
            bbox: _BBox = (
                detection.x1,
                detection.y1,
                detection.x2,
                detection.y2,
            )

            if track_id is None:
                track_id = self._next_id
                self._next_id += 1
                self._tracks[track_id] = _Track(
                    track_id=track_id,
                    class_id=detection.class_id,
                    bbox=bbox,
                    last_timestamp_seconds=timestamp,
                )
            else:
                track = self._tracks[track_id]
                elapsed = timestamp - track.last_timestamp_seconds
                if elapsed > 1e-9:
                    instantaneous_velocity = tuple(
                        (new - old) / elapsed
                        for old, new in zip(track.bbox, bbox)
                    )
                    alpha = self.velocity_smoothing
                    velocity = tuple(
                        alpha * previous + (1.0 - alpha) * current
                        for previous, current in zip(
                            track.velocity,
                            instantaneous_velocity,
                        )
                    )
                else:
                    velocity = track.velocity

                self._tracks[track_id] = _Track(
                    track_id=track_id,
                    class_id=detection.class_id,
                    bbox=bbox,
                    last_timestamp_seconds=timestamp,
                    velocity=velocity,  # type: ignore[arg-type]
                    missed_frames=0,
                )

            output.append(replace(detection, track_id=track_id))

        return output

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._last_timestamp_seconds = None
