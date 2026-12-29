import math
from dataclasses import dataclass, field, replace

from app.services.detection.base import DetectionResult

_BBox = tuple[float, float, float, float]
_INF_COST = 1_000_000.0

# COCO class IDs that belong to the broad vehicle family.
# Cross-class association is allowed only inside this family.
_VEHICLE_CLASS_IDS = frozenset({1, 2, 3, 5, 7})


def _class_family(class_id: int) -> str:
    if class_id in _VEHICLE_CLASS_IDS:
        return "vehicle"
    return f"class:{class_id}"


@dataclass
class _Track:
    track_id: int
    class_id: int
    label: str
    bbox: _BBox
    last_timestamp_seconds: float
    velocity: _BBox = (0.0, 0.0, 0.0, 0.0)
    missed_frames: int = 0
    class_scores: dict[int, float] = field(default_factory=dict)
    class_labels: dict[int, str] = field(default_factory=dict)
    class_observation_count: int = 0
    consensus_class_id: int | None = None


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
    """CPU-only, motion-aware tracker with conservative vehicle class recovery.

    Bounding boxes are motion-predicted from video-relative timestamps and
    assigned globally using Hungarian matching. Person tracks only match person
    detections. Different classes may match only within COCO's vehicle family
    (bicycle, car, motorcycle, bus, truck), and only with strong geometric
    agreement. Raw detector classes remain intact on every DetectionResult.

    A separate confidence-weighted class history provides a consensus label.
    That consensus is metadata, not a rewrite of the original detection.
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
        class_score_decay: float = 0.9,
        class_consensus_threshold: float = 0.65,
        class_switch_threshold: float = 0.8,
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
        if not 0.0 < class_score_decay <= 1.0:
            raise ValueError("class_score_decay must be in (0, 1]")
        if not 0.5 < class_consensus_threshold <= 1.0:
            raise ValueError("class_consensus_threshold must be in (0.5, 1]")
        if not class_consensus_threshold <= class_switch_threshold <= 1.0:
            raise ValueError(
                "class_switch_threshold must be between consensus threshold and 1"
            )

        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.max_age_seconds = max_age_seconds
        self.max_center_distance = max_center_distance
        self.max_match_cost = max_match_cost
        self.velocity_smoothing = velocity_smoothing
        self.max_prediction_seconds = max_prediction_seconds
        self.class_score_decay = class_score_decay
        self.class_consensus_threshold = class_consensus_threshold
        self.class_switch_threshold = class_switch_threshold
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
        same_class = track.class_id == detection.class_id
        if not same_class:
            if _class_family(track.class_id) != _class_family(detection.class_id):
                return None
            # Cross-class recovery is intentionally limited to close, strongly
            # overlapping vehicle boxes; broad center proximity alone is not enough.
        detection_bbox = (
            detection.x1,
            detection.y1,
            detection.x2,
            detection.y2,
        )
        overlap = _iou(predicted_bbox, detection_bbox)
        distance_ratio = _center_distance_ratio(predicted_bbox, detection_bbox)

        if not same_class and (overlap < 0.15 or distance_ratio > 0.85):
            return None
        if (
            overlap < self.iou_threshold
            and distance_ratio > self.max_center_distance
        ):
            return None

        normalized_distance = min(
            distance_ratio / self.max_center_distance,
            1.0,
        )
        cost = 0.65 * (1.0 - overlap) + 0.35 * normalized_distance
        if not same_class:
            cost += 0.12
        return cost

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

        size = track_count + detection_count
        unmatched_cost = 0.45
        costs = [[0.0] * size for _ in range(size)]

        for track_row, track_id in enumerate(track_ids):
            track = self._tracks[track_id]
            predicted = self._predict_bbox(track, timestamp)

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

    def _update_class_evidence(
        self,
        track: _Track,
        detection: DetectionResult,
    ) -> tuple[int | None, str | None, float, str]:
        for class_id in list(track.class_scores):
            track.class_scores[class_id] *= self.class_score_decay

        track.class_scores[detection.class_id] = (
            track.class_scores.get(detection.class_id, 0.0)
            + max(0.0, float(detection.confidence))
        )
        track.class_labels[detection.class_id] = detection.label
        track.class_observation_count += 1

        total_score = sum(track.class_scores.values())
        if total_score <= 0.0:
            return None, None, 0.0, "pending"

        winner_id = max(
            track.class_scores,
            key=lambda class_id: (
                track.class_scores[class_id],
                class_id == detection.class_id,
            ),
        )
        winner_share = track.class_scores[winner_id] / total_score

        if track.consensus_class_id is None:
            if (
                track.class_observation_count >= 2
                and winner_share >= self.class_consensus_threshold
            ):
                track.consensus_class_id = winner_id
        elif winner_id != track.consensus_class_id:
            if winner_share >= self.class_switch_threshold:
                track.consensus_class_id = winner_id

        if track.consensus_class_id is None:
            return None, None, winner_share, "pending"

        consensus_id = track.consensus_class_id
        consensus_share = track.class_scores[consensus_id] / total_score
        return (
            consensus_id,
            track.class_labels[consensus_id],
            consensus_share,
            "confirmed",
        )

    def update(
        self,
        detections: list[DetectionResult],
        timestamp_seconds: float | None = None,
    ) -> list[DetectionResult]:
        timestamp = self._resolve_timestamp(timestamp_seconds)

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
                track = _Track(
                    track_id=track_id,
                    class_id=detection.class_id,
                    label=detection.label,
                    bbox=bbox,
                    last_timestamp_seconds=timestamp,
                )
                self._tracks[track_id] = track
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

                track.class_id = detection.class_id
                track.label = detection.label
                track.bbox = bbox
                track.last_timestamp_seconds = timestamp
                track.velocity = velocity  # type: ignore[assignment]
                track.missed_frames = 0

            (
                consensus_class_id,
                consensus_label,
                class_consensus,
                class_status,
            ) = self._update_class_evidence(track, detection)

            output.append(
                replace(
                    detection,
                    track_id=track_id,
                    consensus_class_id=consensus_class_id,
                    consensus_label=consensus_label,
                    class_consensus=class_consensus,
                    class_observation_count=track.class_observation_count,
                    class_consensus_status=class_status,
                )
            )

        return output

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._last_timestamp_seconds = None
