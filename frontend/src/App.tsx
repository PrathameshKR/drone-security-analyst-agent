import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type FormEvent, type MouseEvent, type ReactNode } from "react";
import {
  Activity, AlertTriangle, ArrowUpRight, Bot, Boxes, Check, ChevronDown,
  CircleDot, FileSearch, Film, FolderOpen, Loader2, MapPin,
  PanelLeftClose, PanelLeftOpen, Play, RefreshCw, Search, Send, Shield, Sparkles, Trash2, Upload, Video, X,
} from "lucide-react";
import "./styles.css";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");
const apiUrl = (path: string) => `${API_BASE}${path}`;

async function api<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers || {});
  if (options.body && !(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  let response: Response;
  try {
    response = await fetch(apiUrl(path), { ...options, headers });
  } catch (error) {
    const target = API_BASE || window.location.origin + " (Vite API proxy)";
    throw new Error(
      `Cannot reach the API at ${target}. Confirm the FastAPI server is running on port 8000 and restart the frontend if its proxy target changed.`,
    );
  }

  if (!response.ok) {
    const rawBody = await response.text().catch(() => "");
    let detail = rawBody;
    try {
      const parsed = JSON.parse(rawBody);
      detail = parsed.detail || parsed.message || rawBody;
    } catch {
      // Keep the plain-text response for proxy and server error pages.
    }
    const requestId = response.headers.get("X-Correlation-ID");
    throw new Error(
      `${detail || `Request failed (${response.status})`}${requestId ? ` · Request ID: ${requestId}` : ""}`,
    );
  }

  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

type VideoAsset = {
  id: string; original_filename: string; file_size_bytes: number;
  duration_seconds: number; fps: number; width: number; height: number;
  frame_count: number; created_at: string;
};
type SurveillanceSession = {
  id: string; video_id: string; status: string; sample_interval_seconds: number;
  sampled_frames_count: number; detections_count: number; detector_enabled: boolean;
  created_at: string; started_at: string | null; completed_at: string | null;
  error_message: string | null;
};
type Detection = {
  track_id?: number; class_id: number; label: string; confidence: number;
  x1: number; y1: number; x2: number; y2: number;
  consensus_label?: string | null; consensus_class_id?: number | null;
  class_consensus?: number | null; class_consensus_status?: string;
};
type FrameRecord = {
  id: number; frame_index: number; video_timestamp_seconds: number;
  detections: Detection[]; thumbnail_url: string | null;
};
type TrackSummary = {
  track_id: number; first_seen_timestamp_seconds: number; last_seen_timestamp_seconds: number;
  observation_count: number; raw_class_counts: Record<string, number>;
  consensus_label: string | null; class_consensus: number | null;
  class_consensus_status: string; class_observation_count: number;
};
type TrackHistory = TrackSummary & {
  observations: Array<Detection & { frame_index: number; video_timestamp_seconds: number }>;
};
type FrameSearchItem = {
  session_id: string;
  frame_record_id: number;
  frame_index: number;
  video_timestamp_seconds: number;
  thumbnail_url: string | null;
  matched_object_count: number;
  telemetry_context: {
    video_timestamp_seconds: number; location_label: string | null;
    latitude: number; longitude: number; altitude_m: number;
    speed_mps: number; heading_degrees: number; source: string;
  } | null;
  objects: Array<{
    track_id: number | null; class_id: number; label: string; confidence: number;
    bbox: { x1: number; y1: number; x2: number; y2: number };
    consensus_label: string | null; class_consensus: number | null;
    class_consensus_status: string | null;
  }>;
};
type FrameSearchPage = { total: number; limit: number; offset: number; items: FrameSearchItem[] };
type SecurityEvent = {
  id: number; session_id: string; zone_id: string; zone_name: string; track_id: number;
  event_type: string; severity: string; entry_frame_index: number;
  entry_timestamp_seconds: number; observed_label: string; consensus_label: string | null;
  confidence: number; bounding_box: Record<string, number>;
  telemetry_context: {
    video_timestamp_seconds: number; location_label: string | null;
    latitude: number; longitude: number; altitude_m: number;
    speed_mps: number; heading_degrees: number; source: string;
  } | null;
};
type Point = { x: number; y: number };
type RestrictedZone = {
  id: string; session_id: string; name: string; polygon: Point[];
  monitored_class_ids: number[]; severity: string; enabled: boolean;
};
type VideoRestrictedZone = {
  id: string; video_id: string; name: string; polygon: Point[];
  monitored_class_ids: number[]; severity: string; enabled: boolean; created_at: string;
};
type TelemetrySample = {
  id: number; session_id: string; video_timestamp_seconds: number;
  latitude: number; longitude: number; altitude_m: number;
  speed_mps: number; heading_degrees: number;
  location_label: string | null; source: string;
};
type VideoAnalysisSummary = {
  session_id: string;
  summary: string | null;
  status: "not_started" | "pending" | "generating" | "ready" | "unavailable" | string;
  model: string | null;
  source_frames_count: number;
  error_message: string | null;
  generated_at: string | null;
};
type AgentResponse = {
  answer: string; model: string; session_id: string | null;
  tool_calls: Array<{ name: string; arguments: Record<string, unknown>; ok: boolean; error: string | null }>;
  total_tool_calls: number; correlation_id: string | null;
};
type AuditLog = {
  id: number; correlation_id: string | null; session_id: string | null; component: string;
  action: string; status: string; level: string; message: string;
  context_json: string; duration_ms: number | null; created_at: string;
};
type AuditPage = { items: AuditLog[]; total: number; limit: number; offset: number };
type ChatMessage = {
  id: string; role: "user" | "assistant"; text: string;
  tools?: AgentResponse["tool_calls"]; model?: string;
};

function fmtTime(seconds: number) {
  const whole = Math.max(0, Math.floor(seconds));
  return `${String(Math.floor(whole / 60)).padStart(2, "0")}:${String(whole % 60).padStart(2, "0")}`;
}
function parseVideoTimestamp(value: string): number | null {
  const parts = value.trim().split(":").map((part) => Number(part));
  if ((parts.length !== 2 && parts.length !== 3) || parts.some((part) => !Number.isFinite(part) || part < 0)) {
    return null;
  }
  if (parts.length === 2) {
    const [minutes, seconds] = parts;
    if (seconds >= 60) return null;
    return minutes * 60 + seconds;
  }
  const [hours, minutes, seconds] = parts;
  if (minutes >= 60 || seconds >= 60) return null;
  return hours * 3600 + minutes * 60 + seconds;
}
function fmtBytes(bytes: number) {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
function statusClass(value: string) {
  return value.toLowerCase().replace(/[^a-z]+/g, "-");
}

export default function App() {
  const [tab, setTab] = useState<"review" | "logs">("review");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [reviewTab, setReviewTab] = useState<"overview" | "tracks" | "zones" | "analyst">("overview");
  const [videos, setVideos] = useState<VideoAsset[]>([]);
  const [sessions, setSessions] = useState<SurveillanceSession[]>([]);
  const [selectedVideoId, setSelectedVideoId] = useState("");
  const [selectedSessionId, setSelectedSessionId] = useState("");
  const [session, setSession] = useState<SurveillanceSession | null>(null);
  const [frames, setFrames] = useState<FrameRecord[]>([]);
  const [tracks, setTracks] = useState<TrackSummary[]>([]);
  const [events, setEvents] = useState<SecurityEvent[]>([]);
  const [zones, setZones] = useState<RestrictedZone[]>([]);
  const [videoZones, setVideoZones] = useState<VideoRestrictedZone[]>([]);
  const [telemetrySamples, setTelemetrySamples] = useState<TelemetrySample[]>([]);
  const [videoSummary, setVideoSummary] = useState<VideoAnalysisSummary | null>(null);
  const [simulateTelemetry, setSimulateTelemetry] = useState(true);
  const [telemetryLatitude, setTelemetryLatitude] = useState("18.5204");
  const [telemetryLongitude, setTelemetryLongitude] = useState("73.8567");
  const [telemetryAltitude, setTelemetryAltitude] = useState("60");
  const [telemetrySpeed, setTelemetrySpeed] = useState("5");
  const [telemetryHeading, setTelemetryHeading] = useState("90");
  const [telemetryInterval, setTelemetryInterval] = useState("1");
  const [telemetryLocations, setTelemetryLocations] = useState("Main gate, Garage, North perimeter, Loading bay");
  const [selectedZoneId, setSelectedZoneId] = useState("");
  const [selectedTrack, setSelectedTrack] = useState<TrackHistory | null>(null);
  const [frameSearchTime, setFrameSearchTime] = useState("");
  const [frameSearchObject, setFrameSearchObject] = useState("");
  const [frameSearchResults, setFrameSearchResults] = useState<FrameSearchPage | null>(null);
  const [frameSearchLoading, setFrameSearchLoading] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [pendingSeekTime, setPendingSeekTime] = useState<number | null>(null);
  const [zonePoints, setZonePoints] = useState<Point[]>([]);
  const [zoneName, setZoneName] = useState("Restricted area");
  const [zoneSeverity, setZoneSeverity] = useState("high");
  const [drawMode, setDrawMode] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [videoToDelete, setVideoToDelete] = useState<VideoAsset | null>(null);
  const [deletingVideoId, setDeletingVideoId] = useState("");
  const [processing, setProcessing] = useState(false);
  const [loadingReview, setLoadingReview] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [logQuery, setLogQuery] = useState("");
  const [logComponent, setLogComponent] = useState("");
  const [auditPage, setAuditPage] = useState<AuditPage | null>(null);
  const [loadingLogs, setLoadingLogs] = useState(false);
  const [apiConnected, setApiConnected] = useState(false);
  const [agentConfigured, setAgentConfigured] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const uploadRef = useRef<HTMLInputElement>(null);
  const alertCountRef = useRef(0);

  const selectedVideo = useMemo(
    () => videos.find((video) => video.id === selectedVideoId) || null,
    [videos, selectedVideoId],
  );
  const activeVideoSession = session?.video_id === selectedVideo?.id ? session : null;
  const showSessionZones = Boolean(activeVideoSession && zones.length > 0);
  const displayedZones: Array<RestrictedZone | VideoRestrictedZone> = showSessionZones ? zones : videoZones;
  const activeTelemetry = useMemo(() => {
    if (!telemetrySamples.length) return null;
    return telemetrySamples.reduce((closest, sample) =>
      Math.abs(sample.video_timestamp_seconds - currentTime) <
      Math.abs(closest.video_timestamp_seconds - currentTime) ? sample : closest
    );
  }, [telemetrySamples, currentTime]);
  const activeFrame = useMemo(() => {
    if (!frames.length) return null;
    let closest = frames[0];
    for (const frame of frames) {
      if (Math.abs(frame.video_timestamp_seconds - currentTime) <
          Math.abs(closest.video_timestamp_seconds - currentTime)) closest = frame;
    }
    return Math.abs(closest.video_timestamp_seconds - currentTime) <= 0.75 ? closest : null;
  }, [frames, currentTime]);

  const activeFrameClassCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const detection of activeFrame?.detections ?? []) {
      const label = detection.consensus_label || detection.label;
      counts.set(label, (counts.get(label) ?? 0) + 1);
    }
    return Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
  }, [activeFrame]);

  const loadVideos = useCallback(async () => {
    const result = await api<VideoAsset[]>("/api/v1/videos");
    setVideos(result);
    if (!selectedVideoId && result.length) setSelectedVideoId(result[0].id);
  }, [selectedVideoId]);

  const loadVideoZones = useCallback(async (videoId: string) => {
    const result = await api<VideoRestrictedZone[]>(`/api/v1/videos/${videoId}/zones`);
    setVideoZones(result);
    if (!selectedSessionId && result.length) {
      setSelectedZoneId((current) =>
        result.some((zone) => zone.id === current) ? current : result[0].id
      );
    }
  }, [selectedSessionId]);

  const loadSessions = useCallback(async (videoId: string) => {
    const result = await api<SurveillanceSession[]>(`/api/v1/videos/${videoId}/sessions`);
    setSessions(result);
    setSelectedSessionId((current) =>
      result.some((item) => item.id === current) ? current : (result[0]?.id || "")
    );
  }, [selectedSessionId]);

  const loadSessionData = useCallback(async (sessionId: string) => {
    setLoadingReview(true);
    try {
      const [sessionResult, frameResult, trackResult, eventResult, zoneResult, telemetryResult, summaryResult] = await Promise.all([
        api<SurveillanceSession>(`/api/v1/sessions/${sessionId}`),
        api<FrameRecord[]>(`/api/v1/sessions/${sessionId}/frames?limit=500`),
        api<TrackSummary[]>(`/api/v1/sessions/${sessionId}/tracks?limit=200`),
        api<SecurityEvent[]>(`/api/v1/sessions/${sessionId}/events?limit=200`),
        api<RestrictedZone[]>(`/api/v1/sessions/${sessionId}/zones`),
        api<TelemetrySample[]>(`/api/v1/sessions/${sessionId}/telemetry`),
        api<VideoAnalysisSummary>(`/api/v1/sessions/${sessionId}/summary`),
      ]);
      setSession(sessionResult);
      setFrames(frameResult);
      setTracks(trackResult);
      setEvents(eventResult);
      alertCountRef.current = eventResult.length;
      setZones(zoneResult);
      setTelemetrySamples(telemetryResult);
      setVideoSummary(summaryResult);
      setSelectedZoneId((current) =>
        zoneResult.some((zone) => zone.id === current) ? current : (zoneResult[0]?.id || current)
      );
      setSelectedTrack(null);
      setFrameSearchResults(null);
    } finally {
      setLoadingReview(false);
    }
  }, []);

  useEffect(() => {
    loadVideos().catch((err: Error) => setError(err.message));
    api<{ agent_configured?: boolean }>("/api/v1/system/readiness")
      .then((system) => {
        setApiConnected(true);
        setAgentConfigured(Boolean(system.agent_configured));
      })
      .catch(() => {
        setApiConnected(false);
        setAgentConfigured(false);
      });
  }, [loadVideos]);

  useEffect(() => {
    if (!selectedVideoId) {
      setSessions([]);
      setVideoZones([]);
      return;
    }
    loadSessions(selectedVideoId).catch((err: Error) => setError(err.message));
    loadVideoZones(selectedVideoId).catch((err: Error) => setError(err.message));
  }, [selectedVideoId, loadSessions, loadVideoZones]);

  useEffect(() => {
    if (!selectedSessionId) {
      setSession(null); setFrames([]); setTracks([]); setEvents([]); setZones([]); setTelemetrySamples([]); setVideoSummary(null);
      alertCountRef.current = 0;
      return;
    }
    loadSessionData(selectedSessionId).catch((err: Error) => setError(err.message));
  }, [selectedSessionId, loadSessionData]);

  useEffect(() => {
    if (!selectedVideoId || !session || !["queued", "processing"].includes(session.status)) return;
    const timer = window.setInterval(() => {
      api<SurveillanceSession>(`/api/v1/sessions/${session.id}`)
        .then(async (fresh) => {
          setSession(fresh);
          if (["queued", "processing"].includes(fresh.status)) {
            try {
              const liveEvents = await api<SecurityEvent[]>(
                `/api/v1/sessions/${fresh.id}/events?limit=200`,
              );
              setEvents(liveEvents);
              if (liveEvents.length > alertCountRef.current) {
                const newAlerts = liveEvents.length - alertCountRef.current;
                const latest = liveEvents[0];
                setNotice(
                  `SECURITY ALERT · ${newAlerts} new restricted-zone entr${newAlerts === 1 ? "y" : "ies"}: ${latest.zone_name} · ${latest.consensus_label || latest.observed_label} · ${fmtTime(latest.entry_timestamp_seconds)}.`,
                );
              }
              alertCountRef.current = liveEvents.length;
            } catch (eventError) {
              setError((eventError as Error).message);
            }
          }
          if (fresh.status === "completed" || fresh.status === "failed") {
            window.clearInterval(timer);
            loadSessionData(fresh.id).catch((err: Error) => setError(err.message));
            loadSessions(selectedVideoId).catch(() => undefined);
          }
        })
        .catch((err: Error) => setError(err.message));
    }, 2000);
    return () => window.clearInterval(timer);
  }, [selectedVideoId, session?.id, session?.status, loadSessionData, loadSessions]);

  useEffect(() => {
    if (reviewTab !== "overview" || pendingSeekTime === null || !videoRef.current) return;
    videoRef.current.currentTime = pendingSeekTime;
    setCurrentTime(pendingSeekTime);
    setPendingSeekTime(null);
  }, [reviewTab, pendingSeekTime, selectedVideoId]);

  useEffect(() => {
    const canvas = overlayRef.current;
    const video = videoRef.current;
    if (!canvas || !selectedVideo) return;
    canvas.width = selectedVideo.width;
    canvas.height = selectedVideo.height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const visibleZones = showSessionZones ? zones : videoZones;
    for (const zone of visibleZones) {
      if (!zone.enabled || zone.polygon.length < 3) continue;
      ctx.beginPath();
      zone.polygon.forEach((point, index) => {
        const x = point.x * canvas.width;
        const y = point.y * canvas.height;
        if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.closePath();
      ctx.fillStyle = "rgba(244, 63, 94, 0.10)";
      ctx.strokeStyle = "rgba(251, 113, 133, 0.9)";
      ctx.lineWidth = Math.max(2, canvas.width / 350);
      ctx.fill(); ctx.stroke();
      ctx.font = `bold ${Math.max(13, canvas.width / 36)}px sans-serif`;
      ctx.fillStyle = "#fecdd3";
      ctx.fillText(zone.name, zone.polygon[0].x * canvas.width, zone.polygon[0].y * canvas.height - 8);
    }

    if (activeFrame) {
      for (const detection of activeFrame.detections || []) {
        const x = detection.x1; const y = detection.y1;
        const width = detection.x2 - detection.x1; const height = detection.y2 - detection.y1;
        ctx.strokeStyle = detection.class_id === 0 ? "#38bdf8" : "#34d399";
        ctx.lineWidth = Math.max(2, canvas.width / 320);
        ctx.strokeRect(x, y, width, height);
        const label = `#${detection.track_id ?? "—"} ${detection.consensus_label || detection.label} ${Math.round(detection.confidence * 100)}%`;
        ctx.font = `bold ${Math.max(12, canvas.width / 42)}px sans-serif`;
        const textWidth = ctx.measureText(label).width + 12;
        const labelY = Math.max(0, y - Math.max(22, canvas.width / 26));
        ctx.fillStyle = "rgba(2, 12, 27, .86)";
        ctx.fillRect(x, labelY, textWidth, Math.max(22, canvas.width / 26));
        ctx.fillStyle = "#e2e8f0";
        ctx.fillText(label, x + 6, labelY + Math.max(16, canvas.width / 45));
      }
    }

    if (zonePoints.length) {
      ctx.beginPath();
      zonePoints.forEach((point, index) => {
        const x = point.x * canvas.width; const y = point.y * canvas.height;
        if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = "#fbbf24";
      ctx.fillStyle = "rgba(251, 191, 36, .14)";
      ctx.lineWidth = Math.max(3, canvas.width / 240);
      if (zonePoints.length > 2) { ctx.closePath(); ctx.fill(); }
      ctx.stroke();
      for (const point of zonePoints) {
        ctx.beginPath();
        ctx.arc(point.x * canvas.width, point.y * canvas.height, Math.max(4, canvas.width / 90), 0, Math.PI * 2);
        ctx.fillStyle = "#fbbf24"; ctx.fill();
      }
    }
    if (video && !video.paused && !video.ended) {
      // The video element drives the overlay through onTimeUpdate; no frame decoding occurs here.
    }
  }, [selectedVideo, activeFrame, zones, videoZones, activeVideoSession?.id, zonePoints, currentTime]);

  const onUpload = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.currentTarget.files?.[0];
    if (!file) return;
    setUploading(true); setError(""); setNotice("");
    try {
      const form = new FormData(); form.append("file", file);
      const uploaded = await api<VideoAsset>("/api/v1/videos", { method: "POST", body: form });
      await loadVideos();
      setSelectedVideoId(uploaded.id);
      setNotice(`Added ${uploaded.original_filename} to the video library.`);
    } catch (err) {
      setError(`Upload failed: ${(err as Error).message}`);
    }
    finally {
      setUploading(false);
      if (uploadRef.current) uploadRef.current.value = "";
    }
  };

  const confirmDeleteVideo = async () => {
    if (!videoToDelete || deletingVideoId) return;
    const target = videoToDelete;
    setDeletingVideoId(target.id);
    setError("");
    setNotice("");
    try {
      await api<void>(`/api/v1/videos/${target.id}`, { method: "DELETE" });
      const remainingVideos = videos.filter((item) => item.id !== target.id);
      setVideos(remainingVideos);
      if (selectedVideoId === target.id) {
        videoRef.current?.pause();
        setSelectedVideoId(remainingVideos[0]?.id || "");
        setSelectedSessionId("");
        setSession(null);
        setFrames([]);
        setTracks([]);
        setEvents([]);
        setZones([]);
        setVideoZones([]);
        setTelemetrySamples([]);
        setSelectedTrack(null);
        setSelectedZoneId("");
        setFrameSearchResults(null);
        setZonePoints([]);
        setDrawMode(false);
      }
      setVideoToDelete(null);
      setNotice(`Deleted ${target.original_filename} and its associated replay data.`);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setDeletingVideoId("");
    }
  };

  const analyzeVideo = async () => {
    if (!selectedVideo || processing) return;
    const hasPendingPolygon = zonePoints.length >= 3;
    if (zonePoints.length > 0 && zonePoints.length < 3) {
      setError("Complete the restricted-zone polygon with at least three points, or cancel drawing, before starting analysis.");
      setReviewTab("overview");
      return;
    }
    setVideoSummary(null);
    setEvents([]);
    setZones([]);
    alertCountRef.current = 0;
    setProcessing(true);
    setError("");
    setNotice("");
    try {
      if (hasPendingPolygon) {
        const savedPolygon = await api<VideoRestrictedZone>(
          `/api/v1/videos/${selectedVideo.id}/zones`,
          {
            method: "POST",
            body: JSON.stringify({
              name: zoneName.trim() || "Restricted area",
              polygon: zonePoints,
              monitored_class_ids: [0, 1, 2, 3, 5, 7],
              severity: zoneSeverity,
              enabled: true,
            }),
          },
        );
        setVideoZones((current) => [...current, savedPolygon]);
        setZonePoints([]);
        setDrawMode(false);
      }

      const sessionPayload: {
        sample_interval_seconds: number;
        simulated_telemetry?: {
          start_latitude: number;
          start_longitude: number;
          altitude_m: number;
          speed_mps: number;
          heading_degrees: number;
          sample_interval_seconds: number;
          location_labels: string[];
        };
      } = { sample_interval_seconds: 1 };

      if (simulateTelemetry) {
        const latitude = Number(telemetryLatitude);
        const longitude = Number(telemetryLongitude);
        const altitude = Number(telemetryAltitude);
        const speed = Number(telemetrySpeed);
        const heading = Number(telemetryHeading);
        const interval = Number(telemetryInterval);
        const locationLabels = telemetryLocations
          .split(",")
          .map((label) => label.trim())
          .filter(Boolean);
        if (
          locationLabels.length < 1 || locationLabels.length > 12 ||
          new Set(locationLabels.map((label) => label.toLocaleLowerCase())).size !== locationLabels.length
        ) {
          throw new Error("Enter 1–12 unique property checkpoint names, separated by commas.");
        }
        if (
          !Number.isFinite(latitude) || latitude < -90 || latitude > 90 ||
          !Number.isFinite(longitude) || longitude < -180 || longitude > 180 ||
          !Number.isFinite(altitude) || altitude < 0 || altitude > 5000 ||
          !Number.isFinite(speed) || speed < 0 || speed > 100 ||
          !Number.isFinite(heading) || heading < 0 || heading >= 360 ||
          !Number.isInteger(interval) || interval < 1 || interval > 60
        ) {
          throw new Error("Check telemetry values: coordinates, altitude, speed, heading and sample interval are outside their allowed ranges.");
        }
        sessionPayload.simulated_telemetry = {
          start_latitude: latitude,
          start_longitude: longitude,
          altitude_m: altitude,
          speed_mps: speed,
          heading_degrees: heading,
          sample_interval_seconds: interval,
          location_labels: locationLabels,
        };
      }

      const created = await api<SurveillanceSession>(
        `/api/v1/videos/${selectedVideo.id}/sessions`,
        { method: "POST", body: JSON.stringify(sessionPayload) },
      );
      setSelectedSessionId(created.id);
      setSession(created);

      const queued = await api<SurveillanceSession>(
        `/api/v1/sessions/${created.id}/process`,
        { method: "POST" },
      );
      setSession(queued);
      const refreshedSessions = await api<SurveillanceSession[]>(
        `/api/v1/videos/${selectedVideo.id}/sessions`,
      );
      setSessions(refreshedSessions);
      setSelectedSessionId(created.id);
      setNotice(
        hasPendingPolygon
          ? "Polygon saved automatically. Analysis started with live restricted-zone monitoring."
          : simulateTelemetry
            ? "Analysis started with simulated drone telemetry synchronized to the video timeline."
            : "Video analysis started at 1 frame per second.",
      );
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setProcessing(false);
    }
  };

  const startProcessing = async () => {
    if (!session) return;
    setProcessing(true); setError(""); setNotice("");
    try {
      const queued = await api<SurveillanceSession>(
        `/api/v1/sessions/${session.id}/process`, { method: "POST" },
      );
      setSession(queued);
      setNotice("Replay processing has been queued.");
    } catch (err) { setError((err as Error).message); }
    finally { setProcessing(false); }
  };

  const seekTo = (seconds: number) => {
    if (videoRef.current) {
      videoRef.current.currentTime = seconds;
      setCurrentTime(seconds);
    } else {
      setPendingSeekTime(seconds);
      setReviewTab("overview");
    }
  };

  const onCanvasClick = (event: MouseEvent<HTMLCanvasElement>) => {
    if (!drawMode) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const point = {
      x: Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)),
      y: Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height)),
    };
    setZonePoints((current) => [...current, point]);
  };

  const saveZone = async () => {
    if (!selectedVideo || zonePoints.length < 3) {
      setError("Select a video and draw at least three points to create a restricted zone.");
      return;
    }
    if (session && ["queued", "processing"].includes(session.status)) {
      setError("This replay is already running. Save the polygon for the next analysis run.");
      return;
    }
    setError(""); setNotice("");
    try {
      const payload = {
        name: zoneName.trim() || "Restricted area",
        polygon: zonePoints,
        monitored_class_ids: [0, 1, 2, 3, 5, 7],
        severity: zoneSeverity,
        enabled: true,
      };
      const template = await api<VideoRestrictedZone>(
        `/api/v1/videos/${selectedVideo.id}/zones`,
        { method: "POST", body: JSON.stringify(payload) },
      );
      setVideoZones((current) => [...current, template]);
      setSelectedZoneId(template.id);
      setZonePoints([]);
      setDrawMode(false);

      const attachToCurrentSession = Boolean(
        session?.video_id === selectedVideo.id
        && ["created", "completed"].includes(session.status),
      );
      if (attachToCurrentSession && session) {
        const attached = await api<RestrictedZone>(`/api/v1/sessions/${session.id}/zones`, {
          method: "POST",
          body: JSON.stringify(payload),
        });
        setZones((current) => [...current, attached]);
        setSelectedZoneId(attached.id);
      }

      setNotice(
        attachToCurrentSession
          ? "Polygon saved to this video and attached to the current replay. New analyses will inherit it automatically."
          : "Polygon saved to this video. It will be retained and monitored automatically when you click Analyze.",
      );
    } catch (err) { setError((err as Error).message); }
  };

  const evaluateZone = async () => {
    if (!session || !selectedZoneId) return;
    setError(""); setNotice("");
    try {
      const result = await api<{ evaluated_frames: number; new_events_count: number; total_events_count: number }>(
        `/api/v1/sessions/${session.id}/zones/${selectedZoneId}/evaluate`,
        { method: "POST" },
      );
      const refreshed = await api<SecurityEvent[]>(`/api/v1/sessions/${session.id}/events?limit=200`);
      setEvents(refreshed);
      setNotice(`Evaluated ${result.evaluated_frames} frames · ${result.new_events_count} new event(s) · ${result.total_events_count} total.`);
    } catch (err) { setError((err as Error).message); }
  };

  const searchIndexedFrames = async (event: FormEvent) => {
    event.preventDefault();
    if (!selectedSessionId) {
      setError("Select a replay session before searching indexed frames.");
      return;
    }
    const params = new URLSearchParams({ limit: "50", offset: "0" });
    if (frameSearchTime.trim()) {
      const timestamp = parseVideoTimestamp(frameSearchTime);
      if (timestamp === null) {
        setFrameSearchResults(null);
        setError("Enter a video time as MM:SS or HH:MM:SS.");
        return;
      }
      if (selectedVideo && timestamp > selectedVideo.duration_seconds) {
        setFrameSearchResults(null);
        setError(
          `The selected video is ${fmtTime(selectedVideo.duration_seconds)} long. Enter a timestamp within that duration, or clear the time field to search the full video.`,
        );
        return;
      }
      params.set("timestamp_seconds", String(timestamp));
      params.set("tolerance_seconds", "0.5");
    }
    if (frameSearchObject.trim()) params.set("object_label", frameSearchObject.trim());
    setFrameSearchLoading(true);
    setError("");
    try {
      const result = await api<FrameSearchPage>(
        `/api/v1/sessions/${selectedSessionId}/frames/search?${params.toString()}`,
      );
      setFrameSearchResults(result);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setFrameSearchLoading(false);
    }
  };

  const openTrack = async (trackId: number) => {
    if (!session) return;
    try {
      const history = await api<TrackHistory>(`/api/v1/sessions/${session.id}/tracks/${trackId}`);
      setSelectedTrack(history);
    } catch (err) { setError((err as Error).message); }
  };

  const askAgent = async (event: FormEvent) => {
    event.preventDefault();
    const prompt = question.trim();
    if (!prompt || asking) return;
    const userMessage: ChatMessage = { id: crypto.randomUUID(), role: "user", text: prompt };
    setMessages((current) => [...current, userMessage]);
    setQuestion(""); setAsking(true); setError("");
    try {
      const response = await api<AgentResponse>("/api/v1/agent/query", {
        method: "POST",
        body: JSON.stringify({ query: prompt, session_id: selectedSessionId || null, max_tool_calls: 6 }),
      });
      setMessages((current) => [...current, {
        id: crypto.randomUUID(), role: "assistant", text: response.answer,
        tools: response.tool_calls, model: response.model,
      }]);
    } catch (err) {
      setMessages((current) => [...current, {
        id: crypto.randomUUID(), role: "assistant", text: `The analyst request failed: ${(err as Error).message}`,
      }]);
    } finally { setAsking(false); }
  };

  const searchLogs = async (event?: FormEvent) => {
    event?.preventDefault();
    setLoadingLogs(true); setError("");
    try {
      const params = new URLSearchParams({ limit: "100", offset: "0" });
      if (selectedSessionId) params.set("session_id", selectedSessionId);
      if (logQuery.trim()) params.set("q", logQuery.trim());
      if (logComponent) params.set("component", logComponent);
      const result = await api<AuditPage>(`/api/v1/logs?${params}`);
      setAuditPage(result);
    } catch (err) { setError((err as Error).message); }
    finally { setLoadingLogs(false); }
  };

  useEffect(() => {
    if (tab === "logs") searchLogs().catch(() => undefined);
    // Trigger a fresh logs query when entering the tab.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tab]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-lockup">
          <div className="brand-mark" aria-label="Drone" title="Drone Security Analysis">
            <svg className="brand-drone" viewBox="0 0 32 32" role="img" aria-hidden="true">
              <g fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 12 8.4 8.4M20 12l3.6-3.6M12 20l-3.6 3.6M20 20l3.6 3.6" />
                <path d="M12.5 13h7a2 2 0 0 1 2 2v2a2 2 0 0 1-2 2h-7a2 2 0 0 1-2-2v-2a2 2 0 0 1 2-2Z" />
                <circle cx="6.5" cy="6.5" r="3.2" />
                <circle cx="25.5" cy="6.5" r="3.2" />
                <circle cx="6.5" cy="25.5" r="3.2" />
                <circle cx="25.5" cy="25.5" r="3.2" />
              </g>
              <circle cx="16" cy="16" r="1.4" fill="currentColor" />
            </svg>
          </div>
          <div>
            <div className="brand-name">FLYTBASE <span>SECURITY SYSTEMS</span></div>
          </div>
        </div>
        <h1 className="topbar-title">Drone Security Analysis</h1>
      </header>

      <div className="workspace">
        <aside className={`sidebar ${sidebarCollapsed ? "is-collapsed" : ""}`}>
          <div className="sidebar-top">
            <div className="side-section-label">WORKSPACE</div>
            <button
              className="sidebar-toggle"
              type="button"
              onClick={() => setSidebarCollapsed((collapsed) => !collapsed)}
              aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
              aria-expanded={!sidebarCollapsed}
              title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            >
              {sidebarCollapsed ? <PanelLeftOpen size={17} /> : <PanelLeftClose size={17} />}
            </button>
          </div>
          <button
            className={`nav-item ${tab === "review" ? "active" : ""}`}
            onClick={() => setTab("review")}
            title="Video review"
            aria-label="Video review"
          >
            <Video size={17} /> <span>Video review</span>
          </button>
          <button
            className={`nav-item ${tab === "logs" ? "active" : ""}`}
            onClick={() => setTab("logs")}
            title="Audit & logs"
            aria-label="Audit & logs"
          >
            <FileSearch size={17} /> <span>Audit & logs</span>
          </button>
          <div className="sidebar-rule" />
          <div className="side-section-label sidebar-status-label">SYSTEM STATUS</div>
          <div className="system-status" title={`API connection: ${apiConnected ? "online" : "offline"}`}><span className={`status-indicator ${apiConnected ? "" : "offline"}`} /> API connection <strong>{apiConnected ? "ONLINE" : "OFFLINE"}</strong></div>
          <div className="system-status" title={`AI analyst: ${agentConfigured ? "configured" : "key required"}`}><span className={`status-indicator ${agentConfigured ? "" : "amber"}`} /> AI analyst <strong>{agentConfigured ? "CONFIGURED" : "KEY REQUIRED"}</strong></div>
          <div className="sidebar-footer" title="Replay mode · 1 frame per second">
            <div className="sidebar-footer-icon"><Activity size={16} /></div>
            <div><strong>Replay mode</strong><span>1 frame / second</span></div>
          </div>
        </aside>

        <main className="main-content">
          <div className="page-heading">
            <div>
              <div className="eyebrow">OPERATIONS / {tab === "review" ? "VIDEO REVIEW" : "OBSERVABILITY"}</div>
              <h1>{tab === "logs" ? "Audit & operational logs" : (
                reviewTab === "overview" ? "Surveillance overview" :
                reviewTab === "tracks" ? "Tracked objects" :
                reviewTab === "zones" ? "Restricted zones" : "AI analyst"
              )}</h1>
              <p>{tab === "logs"
                ? "Search traceable system actions and processing records."
                : reviewTab === "overview"
                  ? "Manage source videos and inspect replay evidence."
                  : reviewTab === "tracks"
                    ? "Inspect object tracks, class consensus and frame-by-frame observations."
                    : reviewTab === "zones"
                      ? "Configure monitored polygons and review deterministic security events."
                      : "Investigate stored surveillance evidence using natural language."
              }</p>
            </div>

          </div>

          {error && <div className="alert error"><AlertTriangle size={16} /> {error}<button onClick={() => setError("")}><X size={15} /></button></div>}
          {notice && (
            <div className={`alert ${notice.startsWith("SECURITY ALERT") ? "warning" : "success"}`}>
              {notice.startsWith("SECURITY ALERT") ? <AlertTriangle size={16} /> : <Check size={16} />}
              {notice}
              <button onClick={() => setNotice("")}><X size={15} /></button>
            </div>
          )}

          {tab === "review" ? (
            <>
              <nav className="review-tabs" aria-label="Video review sections">
                <button className={reviewTab === "overview" ? "active" : ""} onClick={() => setReviewTab("overview")}><Video size={15} /> Overview</button>
                <button className={reviewTab === "tracks" ? "active" : ""} onClick={() => setReviewTab("tracks")}><Boxes size={15} /> Tracked objects <span>{tracks.length}</span></button>
                <button className={reviewTab === "zones" ? "active" : ""} onClick={() => setReviewTab("zones")}><MapPin size={15} /> Restricted zones <span>{session ? zones.length : videoZones.length}</span></button>
                <button className={reviewTab === "analyst" ? "active" : ""} onClick={() => setReviewTab("analyst")}><Bot size={15} /> AI analyst</button>
              </nav>

              {reviewTab === "overview" && (
                <>


                  <div className="overview-workspace">
                    <section className="panel replay-panel">
                      <div className="panel-heading replay-heading">
                        <div><span className="eyebrow">VIDEO EVIDENCE</span><h2>Replay player</h2></div>
                        <div className="player-controls-top">
                          {loadingReview && <span className="muted small"><Loader2 size={13} className="spin" /> Syncing</span>}
                          <select value={selectedSessionId} onChange={(e) => setSelectedSessionId(e.target.value)} disabled={!sessions.length}>
                            <option value="">Select replay session</option>
                            {sessions.map((item) => <option key={item.id} value={item.id}>{item.id.slice(0, 8)} · {item.status}</option>)}
                          </select>
                          {session && <span className={`status-chip ${statusClass(session.status)}`}>{session.status}</span>}
                        </div>
                      </div>

                      {selectedVideo && (
                        <div className="video-summary-card" aria-live="polite">
                          <div className="video-summary-icon"><Sparkles size={16} /></div>
                          <div className="video-summary-copy">
                            <div className="video-summary-heading">AI VIDEO SUMMARY</div>
                            {videoSummary?.status === "ready" && videoSummary.summary ? (
                              <p>{videoSummary.summary}</p>
                            ) : videoSummary?.status === "unavailable" ? (
                              <p>Automatic summary unavailable. Configure GEMINI_API_KEY and check the backend logs, then analyze the video again.</p>
                            ) : session && ["queued", "processing"].includes(session.status) ? (
                              <p>Analyzing the sampled frames and preparing a one-line scene summary…</p>
                            ) : session?.status === "completed" && videoSummary?.status === "not_started" ? (
                              <p>This replay predates automatic summaries. Analyze the video again to generate one.</p>
                            ) : (
                              <p>A one-line visual summary will be generated automatically when analysis completes.</p>
                            )}
                          </div>
                          {videoSummary?.status === "ready" && (
                            <span className="video-summary-meta">GEMINI · {videoSummary.source_frames_count} FRAMES</span>
                          )}
                        </div>
                      )}

                      {selectedVideo ? (
                        <div className="player-evidence-layout">
                          <div className="player-media-column">
                            <div className="player-wrap">
                              <div className="video-stage" style={{
                                aspectRatio: `${selectedVideo.width} / ${selectedVideo.height}`,
                                maxWidth: selectedVideo.height > selectedVideo.width
                                  ? `${Math.round(820 * selectedVideo.width / selectedVideo.height)}px`
                                  : undefined,
                              }}>
                                <video
                                  ref={videoRef}
                                  src={apiUrl(`/api/v1/videos/${selectedVideo.id}/file`)}
                                  controls
                                  playsInline
                                  onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                                  onLoadedMetadata={(e) => setCurrentTime(e.currentTarget.currentTime)}
                                />
                                <canvas
                                  ref={overlayRef}
                                  className={`overlay-canvas ${drawMode ? "drawing" : ""}`}
                                  onClick={onCanvasClick}
                                  style={{ pointerEvents: drawMode ? "auto" : "none" }}
                                />
                                <div className="player-timecode">{fmtTime(currentTime)} <span>/</span> {fmtTime(selectedVideo.duration_seconds)}</div>
                              </div>
                              <div className="player-caption">
                                <span><CircleDot size={13} /> {activeFrame ? `Frame ${activeFrame.frame_index} · ${activeFrame.detections.length} detections` : "No sampled evidence at this timestamp"}</span>
                                <span>{selectedVideo.width} × {selectedVideo.height}</span>
                              </div>
                            </div>
                          </div>

                          <aside className="evidence-rail" aria-label="Replay evidence summary">
                            <section className="evidence-card">
                              <div className="evidence-card-heading">
                                <span>FRAME INTELLIGENCE</span>
                                <span className={`evidence-state ${activeFrame ? "matched" : ""}`}>{activeFrame ? "MATCHED" : "WAITING"}</span>
                              </div>
                              <div className="evidence-primary-value">{activeFrame ? activeFrame.detections.length : "—"}</div>
                              <div className="evidence-description">
                                {activeFrame ? `Objects visible in frame ${activeFrame.frame_index}` : "Move playback to a sampled timestamp to inspect detections."}
                              </div>
                              {activeFrameClassCounts.length > 0 ? (
                                <div className="evidence-class-list">
                                  {activeFrameClassCounts.slice(0, 5).map(([label, count]) => (
                                    <div className="evidence-class-row" key={label}>
                                      <div><span>{label}</span><strong>{count}</strong></div>
                                      <span className="evidence-class-track"><i style={{ width: `${(count / activeFrame!.detections.length) * 100}%` }} /></span>
                                    </div>
                                  ))}
                                </div>
                              ) : (
                                <div className="evidence-no-data">{activeFrame ? "No objects detected in this frame." : "Frame-level evidence will appear here."}</div>
                              )}
                            </section>

                            <section className="evidence-card">
                              <div className="evidence-card-heading"><span>SESSION SNAPSHOT</span><span className="evidence-mini-label">CURRENT REPLAY</span></div>
                              <div className="evidence-stat-grid">
                                <div><strong>{session?.sampled_frames_count ?? frames.length}</strong><span>Frames</span></div>
                                <div><strong>{tracks.length}</strong><span>Tracks</span></div>
                                <div><strong>{events.length}</strong><span>Events</span></div>
                              </div>
                            </section>

                            <section className="evidence-card evidence-events">
                              <div className="evidence-card-heading"><span>SECURITY EVENTS</span><span className="evidence-mini-label">{events.length} RECORDED</span></div>
                              {events.length > 0 ? (
                                <div className="evidence-event-list">
                                  {events.slice(0, 3).map((item) => (
                                    <button className="evidence-event" key={item.id} onClick={() => seekTo(item.entry_timestamp_seconds)}>
                                      <span className="evidence-event-icon"><AlertTriangle size={13} /></span>
                                      <span className="evidence-event-copy">
                                        <strong>{item.event_type.replaceAll("_", " ")}</strong>
                                        <span>{item.zone_name} · {fmtTime(item.entry_timestamp_seconds)}{item.telemetry_context?.location_label ? ` · ${item.telemetry_context.location_label}` : ""}</span>
                                      </span>
                                      <span className={`evidence-severity ${statusClass(item.severity)}`}>{item.severity}</span>
                                    </button>
                                  ))}
                                </div>
                              ) : (
                                <div className="evidence-no-data">No security events recorded for this replay.</div>
                              )}
                            </section>
                          </aside>
                        </div>
                      ) : (
                        <div className="empty-state player-empty"><Video size={30} /><strong>Select a video</strong><span>Upload or choose a source asset to load its replay.</span></div>
                      )}
                      {drawMode && (
                        <div className="zone-draw-toolbar">
                          <span><MapPin size={14} /> Click the video to add polygon points · {zonePoints.length} point(s)</span>
                          <div>
                            <button className="button secondary" onClick={() => { setDrawMode(false); setZonePoints([]); }}>Cancel</button>
                            <button className="button secondary" onClick={() => setZonePoints((points) => points.slice(0, -1))} disabled={!zonePoints.length}>Undo</button>
                            <button className="button primary" onClick={saveZone} disabled={zonePoints.length < 3}>Save zone</button>
                          </div>
                        </div>
                      )}
                      {activeTelemetry && (
                        <div className="telemetry-readout">
                          <div className="telemetry-readout-title">
                            <span><Activity size={14} /> {activeTelemetry.source === "simulated" ? "SIMULATED DRONE TELEMETRY" : "DRONE TELEMETRY"}</span>
                            <span>{fmtTime(activeTelemetry.video_timestamp_seconds)} video time</span>
                          </div>
                          <div className="telemetry-readout-grid">
                            <div><span>PROPERTY LOCATION</span><strong>{activeTelemetry.location_label || "Unlabelled"}</strong></div>
                            <div><span>LATITUDE</span><strong>{activeTelemetry.latitude.toFixed(6)}°</strong></div>
                            <div><span>LONGITUDE</span><strong>{activeTelemetry.longitude.toFixed(6)}°</strong></div>
                            <div><span>ALTITUDE</span><strong>{activeTelemetry.altitude_m.toFixed(1)} m</strong></div>
                            <div><span>SPEED</span><strong>{activeTelemetry.speed_mps.toFixed(1)} m/s</strong></div>
                            <div><span>HEADING</span><strong>{activeTelemetry.heading_degrees.toFixed(0)}°</strong></div>
                            <div><span>SAMPLES</span><strong>{telemetrySamples.length}</strong></div>
                          </div>
                        </div>
                      )}
                      {session?.status === "created" && (
                        <div className="session-action-bar">
                          <span>Session is ready to process at {session.sample_interval_seconds} FPS.</span>
                          <button className="button primary" onClick={startProcessing} disabled={processing}><Play size={15} /> {processing ? "Queueing…" : "Process replay"}</button>
                        </div>
                      )}
                      {session && ["queued", "processing"].includes(session.status) && (
                        <div className="processing-bar"><Loader2 className="spin" size={16} /> Replay processing in progress · {session.sampled_frames_count} frames indexed</div>
                      )}
                      {session?.status === "failed" && <div className="alert error inline-alert">{session.error_message || "Replay processing failed."}</div>}
                    </section>
                    <div className="overview-side-column">
                      <div className="library-upload-row">
                        <button className="button secondary" onClick={() => uploadRef.current?.click()} disabled={uploading}>
                          {uploading ? <Loader2 className="spin" size={16} /> : <Upload size={16} />} Upload video
                        </button>
                        <input ref={uploadRef} type="file" accept="video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm" onChange={onUpload} hidden />
                      </div>
                      <section className="panel video-library">
                      <div className="panel-heading">
                        <div><span className="eyebrow">SOURCE ASSETS</span><h2>Video library</h2></div>
                        <span className="count-pill">{videos.length}</span>
                      </div>
                      {videos.length === 0 ? (
                        <div className="empty-state compact"><FolderOpen size={26} /><strong>No videos uploaded</strong><span>Add a recording to start a replay.</span></div>
                      ) : (
                        <div className="video-list">
                          {videos.map((video) => (
                            <div key={video.id} className={`video-card ${video.id === selectedVideoId ? "selected" : ""}`}>
                              <button className="video-card-select" onClick={() => setSelectedVideoId(video.id)}>
                                <span className="video-thumb"><Film size={18} /></span>
                                <span className="video-meta">
                                  <strong title={video.original_filename}>{video.original_filename}</strong>
                                  <span>{video.width} × {video.height} · {fmtTime(video.duration_seconds)} · {fmtBytes(video.file_size_bytes)}</span>
                                </span>
                                {video.id === selectedVideoId && <span className="selection-dot" />}
                              </button>
                              <button
                                className="video-delete-button"
                                title={`Delete ${video.original_filename}`}
                                aria-label={`Delete ${video.original_filename}`}
                                onClick={() => setVideoToDelete(video)}
                                disabled={deletingVideoId === video.id}
                              >
                                {deletingVideoId === video.id ? <Loader2 size={15} className="spin" /> : <Trash2 size={15} />}
                              </button>
                            </div>
                          ))}
                        </div>
                      )}
                      {selectedVideo && (
                        <div className="session-create">
                          <div className="small-label">SELECTED SOURCE</div>
                          <strong>{selectedVideo.original_filename}</strong>
                          <label className="telemetry-toggle">
                            <input
                              type="checkbox"
                              checked={simulateTelemetry}
                              onChange={(event) => setSimulateTelemetry(event.target.checked)}
                            />
                            <span><Activity size={15} /> Include simulated drone telemetry</span>
                          </label>
                          {simulateTelemetry && (
                            <div className="telemetry-config">
                              <div className="telemetry-config-heading">
                                <span>SIMULATED FLIGHT PATH</span>
                                <span>Video-relative time</span>
                              </div>
                              <div className="telemetry-fields">
                                <label className="telemetry-locations-field">Property checkpoints (in patrol order)
                                  <input type="text" value={telemetryLocations} onChange={(event) => setTelemetryLocations(event.target.value)} placeholder="Main gate, Garage, North perimeter" />
                                </label>
                                <label>Start latitude
                                  <input type="number" min="-90" max="90" step="0.000001" value={telemetryLatitude} onChange={(event) => setTelemetryLatitude(event.target.value)} />
                                </label>
                                <label>Start longitude
                                  <input type="number" min="-180" max="180" step="0.000001" value={telemetryLongitude} onChange={(event) => setTelemetryLongitude(event.target.value)} />
                                </label>
                                <label>Altitude (m)
                                  <input type="number" min="0" max="5000" step="1" value={telemetryAltitude} onChange={(event) => setTelemetryAltitude(event.target.value)} />
                                </label>
                                <label>Speed (m/s)
                                  <input type="number" min="0" max="100" step="0.1" value={telemetrySpeed} onChange={(event) => setTelemetrySpeed(event.target.value)} />
                                </label>
                                <label>Heading (°)
                                  <input type="number" min="0" max="359.99" step="1" value={telemetryHeading} onChange={(event) => setTelemetryHeading(event.target.value)} />
                                </label>
                                <label>Telemetry interval (s)
                                  <input type="number" min="1" max="60" step="1" value={telemetryInterval} onChange={(event) => setTelemetryInterval(event.target.value)} />
                                </label>
                              </div>
                              <p>Generates timestamped GPS-style samples and assigns these named checkpoints in order across the video timeline. Checkpoint labels and coordinates are synthetic scenario data, not live GPS or real geofences.</p>
                            </div>
                          )}
                          <button className="button primary full" onClick={analyzeVideo} disabled={processing || !selectedVideo}>
                            {processing ? <Loader2 size={15} className="spin" /> : <Play size={15} />}
                            {processing ? "Starting analysis…" : "Analyze"}
                          </button>
                        </div>
                      )}
                    </section>
                      <section className="panel timeline-panel overview-timeline-panel">
                    <div className="panel-heading">
                      <div><span className="eyebrow">SOURCE TIMECODE</span><h2>Evidence timeline</h2></div>
                      <span className="muted small">{frames.length} indexed frames · {events.length} event markers</span>
                    </div>
                    <div className="timeline-ruler">
                      {frames.length ? frames.map((frame) => {
                        const hasEvents = events.some((item) => item.entry_frame_index === frame.frame_index);
                        return (
                          <button key={frame.id} className={`timeline-mark ${hasEvents ? "event-mark" : ""} ${activeFrame?.id === frame.id ? "current" : ""}`} title={`Frame ${frame.frame_index} · ${fmtTime(frame.video_timestamp_seconds)}`} onClick={() => seekTo(frame.video_timestamp_seconds)}>
                            <span className="mark-line" /><span className="mark-dot" />
                            <span className="mark-label">{fmtTime(frame.video_timestamp_seconds)}</span>
                          </button>
                        );
                      }) : <div className="timeline-empty">Process a replay to populate frame timestamps.</div>}
                    </div>
                  </section>
                    </div>
                  </div>

                  <section className="panel frame-search-panel">
                    <div className="panel-heading">
                      <div><span className="eyebrow">INDEXED FRAME RETRIEVAL</span><h2><Search size={16} /> Search by time or object</h2></div>
                      <span className="count-pill">{frameSearchResults?.total ?? 0} matches</span>
                    </div>
                    <form className="frame-search-form" onSubmit={searchIndexedFrames}>
                      <label><span>Source video time</span><input value={frameSearchTime} onChange={(e) => setFrameSearchTime(e.target.value)} placeholder="00:15 or 00:01:20" /></label>
                      <label><span>Object label</span><input value={frameSearchObject} onChange={(e) => setFrameSearchObject(e.target.value)} placeholder="car, person, motorcycle…" /></label>
                      <button className="button primary" type="submit" disabled={frameSearchLoading || !selectedSessionId}>
                        {frameSearchLoading ? <Loader2 size={15} className="spin" /> : <Search size={15} />} Search frames
                      </button>
                      <span className="frame-search-help">
                        Search time as MM:SS / HH:MM:SS. This video is {selectedVideo ? fmtTime(selectedVideo.duration_seconds) : "—"} long. Time and object filters are combined; clear the time field to search the entire video for an object.
                      </span>
                    </form>
                    {frameSearchResults && (
                      <div className="frame-search-results">
                        {frameSearchResults.items.length ? frameSearchResults.items.map((item) => (
                          <button key={item.frame_record_id} className="frame-search-result" onClick={() => seekTo(item.video_timestamp_seconds)}>
                            <span className="frame-search-thumbnail">{item.thumbnail_url ? <img src={apiUrl(item.thumbnail_url)} alt="" /> : <Film size={17} />}</span>
                            <span className="frame-search-result-main">
                              <strong>Frame {item.frame_index} · {fmtTime(item.video_timestamp_seconds)}</strong>
                              <span>{item.matched_object_count
                                ? item.objects.map((object) => `${object.label}${object.track_id === null ? "" : ` #${object.track_id}`}`).join(", ")
                                : "No detected objects in this sampled frame"}</span>
                              {item.telemetry_context?.location_label && (
                                <span className="frame-search-location">DRONE LOCATION · {item.telemetry_context.location_label}</span>
                              )}
                            </span>
                            <ArrowUpRight size={15} />
                          </button>
                        )) : <div className="frame-search-empty">No indexed frames matched these filters.</div>}
                        <div className="frame-search-footer">Showing {frameSearchResults.items.length} of {frameSearchResults.total} matching sampled frames.</div>
                      </div>
                    )}
                  </section>

                  <section className="metrics-grid metrics-grid-bottom" aria-label="Analysis summary">
                    <Metric icon={<Film size={16} />} label="VIDEO LIBRARY" value={String(videos.length).padStart(2, "0")} detail="Uploaded assets" />
                    <Metric icon={<Activity size={16} />} label="SAMPLED FRAMES" value={String(session?.sampled_frames_count ?? 0)} detail="Replay observations" />
                    <Metric icon={<Boxes size={16} />} label="DETECTIONS" value={String(session?.detections_count ?? 0)} detail={session?.detector_enabled ? "YOLO ONNX · CPU" : "Detector not configured"} />
                    <Metric icon={<AlertTriangle size={16} />} label="SECURITY EVENTS" value={String(events.length)} detail="Recorded rule events" />
                  </section>
                </>
              )}

              {reviewTab === "tracks" && (
                <section className="panel workspace-panel">
                  <div className="panel-heading">
                    <div><span className="eyebrow">DETECTION HISTORY</span><h2>Tracked objects</h2></div>
                    <span className="count-pill">{tracks.length}</span>
                  </div>
                  {tracks.length ? (
                    <div className="data-list">
                      {tracks.map((track) => (
                        <button className={`data-row ${selectedTrack?.track_id === track.track_id ? "selected" : ""}`} key={track.track_id} onClick={() => openTrack(track.track_id)}>
                          <div className="track-avatar">#{track.track_id}</div>
                          <div className="data-row-main">
                            <strong>{track.consensus_label || Object.keys(track.raw_class_counts)[0] || "Unknown object"}</strong>
                            <span>{track.observation_count} observations · {fmtTime(track.first_seen_timestamp_seconds)}–{fmtTime(track.last_seen_timestamp_seconds)}</span>
                          </div>
                          <span className={`confidence-tag ${track.class_consensus_status}`}>{track.class_consensus_status === "confirmed" ? "CONFIRMED" : "PENDING"}</span>
                          <ChevronDown size={14} className="row-chevron" />
                        </button>
                      ))}
                    </div>
                  ) : <div className="empty-state compact"><Boxes size={24} /><strong>No object tracks</strong><span>Track history appears after detection processing.</span></div>}
                  {selectedTrack && (
                    <div className="track-detail">
                      <div className="track-detail-heading"><strong>Track #{selectedTrack.track_id} history</strong><button className="text-button" onClick={() => setSelectedTrack(null)}>Close</button></div>
                      <div className="track-stats">
                        <span><b>{selectedTrack.observation_count}</b> observations</span>
                        <span><b>{selectedTrack.class_consensus_status}</b> consensus</span>
                        <span><b>{selectedTrack.class_consensus === null ? "—" : `${(selectedTrack.class_consensus * 100).toFixed(0)}%`}</b> score share</span>
                      </div>
                      <div className="observation-list">
                        {selectedTrack.observations.slice(-8).map((item) => (
                          <button key={item.frame_index} onClick={() => { setReviewTab("overview"); seekTo(item.video_timestamp_seconds); }}>
                            <span>{fmtTime(item.video_timestamp_seconds)}</span><strong>Frame {item.frame_index}</strong><span>{item.label}</span>
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </section>
              )}

              {reviewTab === "zones" && (
                <div className="zone-workspace">
                  <section className="panel">
                    <div className="panel-heading">
                      <div><span className="eyebrow">RULE ENGINE</span><h2>Restricted-zone configuration</h2></div>
                      <span className="count-pill">{displayedZones.length} zones</span>
                    </div>
                    <div className="zone-editor">
                      <div className="zone-editor-intro"><MapPin size={17} /><span>Draw and save polygons against the selected source video before analysis. Saved zones remain attached to that video and are automatically copied into every new replay session.</span></div>
                      <div className="zone-form">
                        <input value={zoneName} onChange={(e) => setZoneName(e.target.value)} placeholder="Zone name" aria-label="Zone name" />
                        <select value={zoneSeverity} onChange={(e) => setZoneSeverity(e.target.value)} aria-label="Zone severity">
                          <option value="high">High severity</option><option value="medium">Medium severity</option><option value="low">Low severity</option>
                        </select>
                      </div>
                      <div className="zone-actions">
                        <button className="button secondary" onClick={() => setReviewTab("overview")}><Video size={15} /> Open replay to draw</button>
                        <button className={`button ${drawMode ? "warning" : "secondary"}`} onClick={() => { setReviewTab("overview"); setDrawMode(true); setZonePoints([]); }} disabled={!selectedVideo || Boolean(activeVideoSession && ["processing", "queued"].includes(activeVideoSession.status))}>
                          <MapPin size={15} /> {drawMode ? "Continue drawing" : "Draw zone"}
                        </button>
                        <button className="button primary" onClick={saveZone} disabled={!selectedVideo || zonePoints.length < 3}><Check size={15} /> Save polygon ({zonePoints.length})</button>
                        {drawMode && <button className="icon-button" title="Undo point" onClick={() => setZonePoints((points) => points.slice(0, -1))}><X size={15} /></button>}
                      </div>
                      {displayedZones.length > 0 && (
                        <div className="zone-select-row">
                          <select value={selectedZoneId} onChange={(e) => setSelectedZoneId(e.target.value)} aria-label="Select restricted zone">
                            {displayedZones.map((zone) => <option key={zone.id} value={zone.id}>{zone.name} · {zone.severity}</option>)}
                          </select>
                          {showSessionZones && activeVideoSession && <button className="button secondary" onClick={evaluateZone} disabled={activeVideoSession.status !== "completed"}>Evaluate replay</button>}
                        </div>
                      )}
                      <div className="zone-footnote">
                        Monitored classes: person, bicycle, car, motorcycle, bus and truck. During Analyze, each sampled frame is checked for outside-to-inside zone entry and alerts are raised live. Detection requires the YOLO model to be configured.
                      </div>
                    </div>
                  </section>

                  <section className="panel">
                    <div className="panel-heading">
                      <div><span className="eyebrow">SECURITY REVIEW</span><h2>Security events</h2></div>
                      <span className="count-pill alert-count">{events.length}</span>
                    </div>
                    {events.length ? (
                      <div className="data-list">
                        {events.map((item) => (
                          <button className="event-row" key={item.id} onClick={() => { setReviewTab("overview"); seekTo(item.entry_timestamp_seconds); }}>
                            <div className="event-severity"><AlertTriangle size={15} /></div>
                            <div className="data-row-main">
                              <strong>{item.event_type.replaceAll("_", " ")}</strong>
                              <span>{item.zone_name} · Track #{item.track_id} · {item.consensus_label || item.observed_label}{item.telemetry_context?.location_label ? ` · ${item.telemetry_context.location_label}` : ""}</span>
                            </div>
                            <div className="event-time"><strong>{fmtTime(item.entry_timestamp_seconds)}</strong><span>Frame {item.entry_frame_index}</span></div>
                          </button>
                        ))}
                      </div>
                    ) : <div className="empty-state compact"><Shield size={24} /><strong>No security events yet</strong><span>Run Analyze with a configured detector. New zone-entry alerts will appear here while frames are processed.</span></div>}
                  </section>
                </div>
              )}

              {reviewTab === "analyst" && (
                <section className="panel analyst-panel workspace-panel">
                  <div className="panel-heading">
                    <div><span className="eyebrow">NATURAL LANGUAGE INVESTIGATION</span><h2><Bot size={18} /> AI analyst</h2></div>
                    <span className="ai-chip">GEMINI TOOL AGENT</span>
                  </div>
                  <div className="chat-feed">
                    {messages.length === 0 ? (
                      <div className="chat-welcome">
                        <div className="chat-icon"><Bot size={21} /></div>
                        <strong>Ask about this replay</strong>
                        <span>The analyst searches stored events, object tracks, frame evidence and zone configuration.</span>
                        <div className="suggested-prompts">
                          <button onClick={() => setQuestion("Summarize the key security events in this replay.")}>Summarize security events <ArrowUpRight size={13} /></button>
                          <button onClick={() => setQuestion("Which objects remained visible for the longest time?")}>Longest-observed objects <ArrowUpRight size={13} /></button>
                          {telemetrySamples.length > 0 && (
                            <>
                              <button onClick={() => setQuestion("What were the drone's position, altitude, speed and heading around 00:03? State clearly whether the telemetry is simulated.")}>
                                Query drone telemetry <ArrowUpRight size={13} />
                              </button>
                              <button onClick={() => setQuestion("Summarize detected objects and security alerts by property checkpoint, correlating each item with its video-relative timestamp and simulated telemetry.")}>
                                Activity by property location <ArrowUpRight size={13} />
                              </button>
                            </>
                          )}
                        </div>
                      </div>
                    ) : messages.map((message) => (
                      <div className={`chat-message ${message.role}`} key={message.id}>
                        <div className="message-avatar">{message.role === "assistant" ? <Bot size={15} /> : "You"}</div>
                        <div className="message-content">
                          <div className="message-role">{message.role === "assistant" ? "ANALYST" : "YOU"}</div>
                          <p>{message.text}</p>
                          {message.tools && message.tools.length > 0 && (
                            <div className="tool-trace">
                              <span>TOOLS USED · {message.tools.length}</span>
                              {message.tools.map((tool, index) => <div key={index}><i className={tool.ok ? "trace-ok" : "trace-fail"} />{tool.name}</div>)}
                            </div>
                          )}
                        </div>
                      </div>
                    ))}
                    {asking && <div className="thinking-line"><Loader2 size={14} className="spin" /> Investigating evidence…</div>}
                  </div>
                  <form className="chat-composer" onSubmit={askAgent}>
                    <textarea value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="Ask a question about the surveillance evidence…" rows={2} />
                    <button className="send-button" type="submit" disabled={!question.trim() || asking}><Send size={16} /></button>
                  </form>
                  <div className="chat-scope">{selectedSessionId ? `Scope: session ${selectedSessionId.slice(0, 8)} · read-only investigation` : "Scope: all indexed sessions · read-only investigation"}</div>
                </section>
              )}
            </>
          ) : (
            <section className="panel logs-panel">
              <div className="logs-search-header">
                <div><span className="eyebrow">OBSERVABILITY INDEX</span><h2>Search audit records</h2></div>
                <span className="count-pill">{auditPage?.total ?? 0} records</span>
              </div>
              <form className="logs-filters" onSubmit={searchLogs}>
                <label><span>Search text</span><div className="search-input"><Search size={15} /><input value={logQuery} onChange={(e) => setLogQuery(e.target.value)} placeholder="Action, message or context" /></div></label>
                <label><span>Component</span><select value={logComponent} onChange={(e) => setLogComponent(e.target.value)}><option value="">All components</option><option value="api">API</option><option value="processor">Processor</option><option value="rules">Rules</option><option value="agent">Agent</option></select></label>
                <button className="button primary" type="submit" disabled={loadingLogs}>{loadingLogs ? <Loader2 size={15} className="spin" /> : <Search size={15} />} Search logs</button>
              </form>
              <div className="logs-table-wrap">
                <table className="logs-table">
                  <thead><tr><th>TIME</th><th>COMPONENT</th><th>ACTION</th><th>STATUS</th><th>MESSAGE</th><th>DURATION</th></tr></thead>
                  <tbody>
                    {auditPage?.items.map((item) => (
                      <tr key={item.id}>
                        <td className="log-time">{new Date(item.created_at).toLocaleString()}</td>
                        <td><span className="component-chip">{item.component}</span></td>
                        <td className="mono">{item.action}</td>
                        <td><span className={`status-chip ${statusClass(item.status)}`}>{item.status}</span></td>
                        <td>{item.message}<div className="log-context">{item.session_id ? `Session ${item.session_id.slice(0, 8)}` : "Global"}{item.correlation_id ? ` · Correlation ${item.correlation_id.slice(0, 12)}` : ""}</div></td>
                        <td className="mono">{item.duration_ms === null ? "—" : `${item.duration_ms.toFixed(1)} ms`}</td>
                      </tr>
                    ))}
                    {!auditPage?.items.length && <tr><td colSpan={6} className="table-empty">No audit records match these filters.</td></tr>}
                  </tbody>
                </table>
              </div>
              <div className="logs-footer"><span>Showing {auditPage?.items.length ?? 0} of {auditPage?.total ?? 0} records · newest first</span><button className="button secondary" onClick={() => searchLogs()} disabled={loadingLogs}><RefreshCw size={14} /> Refresh</button></div>
            </section>
          )}

          <footer className="footer-bar">
            <span>FLYTBASE DRONE SECURITY ANALYST</span>
            <span>REPLAY ANALYSIS · 1 FPS · CPU-FIRST PIPELINE</span>
            <span>Evidence-led decisions <CircleDot size={11} /></span>
          </footer>
        </main>
      </div>
      {videoToDelete && (
        <div className="modal-backdrop" role="presentation">
          <section className="confirm-dialog" role="dialog" aria-modal="true" aria-labelledby="delete-video-title">
            <div className="confirm-icon"><Trash2 size={20} /></div>
            <div className="eyebrow">PERMANENT ACTION</div>
            <h2 id="delete-video-title">Delete this video?</h2>
            <p><strong>{videoToDelete.original_filename}</strong> and all associated replay sessions, sampled frames, object tracks, restricted zones and security events will be deleted. Audit history will be retained.</p>
            <div className="confirm-actions">
              <button className="button secondary" onClick={() => setVideoToDelete(null)} disabled={Boolean(deletingVideoId)}>Cancel</button>
              <button className="button danger" onClick={confirmDeleteVideo} disabled={Boolean(deletingVideoId)}>
                {deletingVideoId ? <Loader2 size={15} className="spin" /> : <Trash2 size={15} />}
                {deletingVideoId ? "Deleting…" : "Delete video"}
              </button>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}

function Metric({ icon, label, value, detail }: { icon: ReactNode; label: string; value: string; detail: string }) {
  return (
    <div className="metric-card">
      <div className="metric-top"><span className="metric-icon">{icon}</span><span>{label}</span></div>
      <strong>{value}</strong>
      <span className="metric-detail">{detail}</span>
    </div>
  );
}
