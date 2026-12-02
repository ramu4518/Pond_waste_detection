import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from "react";

const API_URL = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";
const LIVE_URL = API_URL.replace(/^http/, "ws") + "/api/live";
const MAX_FILE_BYTES = 200 * 1024 * 1024;
const MAX_CAPTURE_WIDTH = 1280;
const FRAME_INTERVAL_MS = 250;
const ignoreVideoEnd = () => {};

type SourceMode = "upload" | "camera";

type ModelOption = {
  id: string;
  label: string;
  available: boolean;
};

type Job = {
  id: string;
  status: "queued" | "processing" | "completed" | "failed";
  model_id: string;
  model_label: string;
  confidence: number;
  created_at: string;
  progress: number;
  error: string | null;
  summary?: {
    detection_count: number;
    frames_with_detections: number;
    counts_by_class: Record<string, number>;
    count_mode: "confirmed_tracks" | "frame_detections";
    source: SourceMode;
  };
};

type DetectionBox = {
  class: string;
  confidence: number;
  track_id?: number;
  confirmed?: boolean;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
};

type DetectionFrame = {
  frame: number;
  timestamp: number;
  boxes: DetectionBox[];
};

type JobResult = {
  fps: number;
  width: number;
  height: number;
  frame_count: number;
  detection_count: number;
  frames_with_detections: number;
  counts_by_class: Record<string, number>;
  count_mode: "confirmed_tracks" | "frame_detections";
  source: SourceMode;
  frames_truncated?: boolean;
  frames: DetectionFrame[];
};

type LiveFrameSummary = {
  frame_count: number;
  detection_count: number;
  frames_with_detections: number;
  counts_by_class: Record<string, number>;
};

function formatDate(value: string) {
  return new Date(value).toLocaleString();
}

function App() {
  const [models, setModels] = useState<ModelOption[]>([]);
  const [modelId, setModelId] = useState("main");
  const [sourceMode, setSourceMode] = useState<SourceMode>("upload");
  const [file, setFile] = useState<File | null>(null);
  const [cameraStream, setCameraStream] = useState<MediaStream | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [result, setResult] = useState<JobResult | null>(null);
  const [liveSummary, setLiveSummary] = useState<LiveFrameSummary | null>(null);
  const [liveBoxes, setLiveBoxes] = useState<DetectionBox[]>([]);
  const [liveRunning, setLiveRunning] = useState(false);
  const [history, setHistory] = useState<Job[]>([]);
  const [confidence, setConfidence] = useState(0.35);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");
  const videoRef = useRef<HTMLVideoElement>(null);
  const socketRef = useRef<WebSocket | null>(null);
  const cameraStreamRef = useRef<MediaStream | null>(null);
  const sessionIdRef = useRef<string | null>(null);
  const sessionStartedAtRef = useRef(0);
  const pendingFrameRef = useRef<(() => void) | null>(null);
  const sourceModeRef = useRef<SourceMode>("upload");

  const selectedModel = models.find((model) => model.id === modelId);
  const apiUnavailable = models.length === 0;
  const availableModels = models.filter((model) => model.available);
  const videoUrl = useMemo(
    () => (file ? URL.createObjectURL(file) : null),
    [file],
  );

  const refreshHistory = useCallback(async () => {
    try {
      const response = await fetch(`${API_URL}/api/jobs?limit=8`);
      if (!response.ok) throw new Error("Could not load recent jobs.");
      setHistory((await response.json()) as Job[]);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Could not load recent jobs.",
      );
    }
  }, []);

  useEffect(() => {
    let active = true;
    async function initialize() {
      try {
        const [modelsResponse, jobsResponse] = await Promise.all([
          fetch(`${API_URL}/api/models`),
          fetch(`${API_URL}/api/jobs?limit=8`),
        ]);
        if (!modelsResponse.ok || !jobsResponse.ok) {
          throw new Error("The dashboard API returned an error.");
        }
        const loadedModels = (await modelsResponse.json()) as ModelOption[];
        const loadedJobs = (await jobsResponse.json()) as Job[];
        if (active) {
          setModels(loadedModels);
          setHistory(loadedJobs);
          const firstAvailable = loadedModels.find((model) => model.available);
          if (firstAvailable) setModelId(firstAvailable.id);
        }
      } catch {
        if (active) {
          setError("Cannot reach the API. Start the dashboard backend and retry.");
        }
      }
    }
    void initialize();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!videoUrl) return;
    return () => URL.revokeObjectURL(videoUrl);
  }, [videoUrl]);

  useEffect(() => {
    return () => {
      socketRef.current?.close();
      cameraStreamRef.current?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  useEffect(() => {
    if (!job || (job.status !== "queued" && job.status !== "processing")) return;
    let active = true;
    const timer = window.setInterval(async () => {
      try {
        const response = await fetch(`${API_URL}/api/jobs/${job.id}`);
        if (!response.ok) throw new Error("Could not check the job status.");
        const updated = (await response.json()) as Job;
        if (!active) return;
        setJob(updated);
        if (updated.status === "completed") {
          const resultResponse = await fetch(
            `${API_URL}/api/jobs/${job.id}/result`,
          );
          if (!resultResponse.ok) throw new Error("Could not load detections.");
          setResult((await resultResponse.json()) as JobResult);
          window.clearInterval(timer);
          void refreshHistory();
        } else if (updated.status === "failed") {
          window.clearInterval(timer);
          setError(updated.error ?? "Video processing failed.");
          void refreshHistory();
        }
      } catch (requestError) {
        if (active) {
          setError(
            requestError instanceof Error
              ? requestError.message
              : "Could not check the job status.",
          );
          window.clearInterval(timer);
        }
      }
    }, 1200);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [job?.id, job?.status, refreshHistory]);

  const chooseFile = (selected: File | undefined) => {
    setError("");
    setResult(null);
    setJob(null);
    setLiveSummary(null);
    setLiveBoxes([]);
    if (!selected) return;
    if (!/\.(mp4|mov|avi|mkv)$/i.test(selected.name)) {
      setFile(null);
      setError("Choose an MP4, MOV, AVI, or MKV video.");
      return;
    }
    if (selected.size > MAX_FILE_BYTES) {
      setFile(null);
      setError("Video uploads are limited to 200 MB.");
      return;
    }
    setFile(selected);
  };

  const finishLiveSession = async (sessionId: string) => {
    sessionIdRef.current = null;
    setLiveRunning(false);
    setBusy(false);
    try {
      const [jobResponse, resultResponse] = await Promise.all([
        fetch(`${API_URL}/api/jobs/${sessionId}`),
        fetch(`${API_URL}/api/jobs/${sessionId}/result`),
      ]);
      if (!jobResponse.ok) throw new Error("Could not load the live session.");
      const completedJob = (await jobResponse.json()) as Job;
      setJob(completedJob);
      if (resultResponse.ok) {
        setResult((await resultResponse.json()) as JobResult);
      } else if (completedJob.status === "failed") {
        setError(completedJob.error ?? "Live detection failed.");
      }
      void refreshHistory();
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Could not load the live session.",
      );
    }
  };

  const startLiveSession = async () => {
    if (!selectedModel?.available || busy || liveRunning) return;
    if (sourceMode !== "camera") return;
    setBusy(true);
    setError("");
    setResult(null);
    setJob(null);
    setLiveSummary({
      frame_count: 0,
      detection_count: 0,
      frames_with_detections: 0,
      counts_by_class: {},
    });
    setLiveBoxes([]);
    sourceModeRef.current = sourceMode;
    let activeCamera = cameraStream;
    try {
      if (sourceMode === "camera" && !activeCamera) {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error("Camera access is not available in this browser.");
        }
        activeCamera = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        cameraStreamRef.current = activeCamera;
        setCameraStream(activeCamera);
      }

      const socket = new WebSocket(LIVE_URL);
      socketRef.current = socket;
      await new Promise<void>((resolve, reject) => {
        let sessionCreated = false;
        let ready = false;
        socket.onopen = () => {
          socket.send(JSON.stringify({
            model_id: modelId,
            confidence,
            source: sourceMode,
          }));
        };
        socket.onmessage = (event) => {
          const message = JSON.parse(String(event.data)) as {
            type: string;
            id?: string;
            detail?: string;
            frame?: number;
            boxes?: DetectionBox[];
            detection_count?: number;
            frames_with_detections?: number;
            counts_by_class?: Record<string, number>;
          };
          if (message.type === "error") {
            const messageError = new Error(message.detail ?? "Live detection failed.");
            setError(messageError.message);
            if (!ready) reject(messageError);
            socket.close();
            return;
          }
          if (message.type === "started" && message.id) {
            sessionCreated = true;
            sessionIdRef.current = message.id;
            setJob({
              id: message.id,
              status: "queued",
              model_id: modelId,
              model_label: selectedModel.label,
              confidence,
              created_at: new Date().toISOString(),
              progress: 0,
              error: null,
            });
            return;
          }
          if (message.type === "ready") {
            ready = true;
            sessionStartedAtRef.current = performance.now();
            setLiveRunning(true);
            setBusy(false);
            resolve();
            return;
          }
          if (message.type === "frame") {
            setLiveBoxes(message.boxes ?? []);
            setLiveSummary({
              frame_count: message.frame ?? 0,
              detection_count: message.detection_count ?? 0,
              frames_with_detections: message.frames_with_detections ?? 0,
              counts_by_class: message.counts_by_class ?? {},
            });
            pendingFrameRef.current?.();
            pendingFrameRef.current = null;
          }
        };
        socket.onerror = () => {
          const socketError = new Error("Could not connect to the live detection API.");
          if (!ready) reject(socketError);
          setError(socketError.message);
          socket.close();
        };
        socket.onclose = () => {
          pendingFrameRef.current?.();
          pendingFrameRef.current = null;
          socketRef.current = null;
          if (!ready) {
            reject(new Error("The live session closed before the model was ready."));
          }
          if (sourceModeRef.current === "camera") {
            cameraStreamRef.current?.getTracks().forEach((track) => track.stop());
            cameraStreamRef.current = null;
            setCameraStream(null);
          }
          const sessionId = sessionCreated ? sessionIdRef.current : null;
          if (sessionId) void finishLiveSession(sessionId);
          else setBusy(false);
        };
      });
    } catch (requestError) {
      activeCamera?.getTracks().forEach((track) => track.stop());
      cameraStreamRef.current = null;
      setCameraStream(null);
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Could not start live detection.",
      );
      setBusy(false);
    }
  };

  const submitVideo = async () => {
    if (!file || !selectedModel?.available || busy) return;
    if (job?.status === "queued" || job?.status === "processing") return;
    setBusy(true);
    setError("");
    setResult(null);
    setJob(null);
    setLiveSummary(null);
    setLiveBoxes([]);

    const formData = new FormData();
    formData.append("file", file);
    formData.append("model_id", modelId);
    formData.append("confidence", String(confidence));
    try {
      const response = await fetch(`${API_URL}/api/jobs`, {
        method: "POST",
        body: formData,
      });
      const submittedJob = (await response.json()) as {
        id?: string;
        detail?: string;
      };
      if (!response.ok) {
        throw new Error(submittedJob.detail ?? "Could not start video analysis.");
      }
      if (!submittedJob.id) {
        throw new Error("The API did not return a video analysis ID.");
      }
      setJob({
        id: submittedJob.id,
        status: "queued",
        model_id: modelId,
        model_label: selectedModel.label,
        confidence,
        created_at: new Date().toISOString(),
        progress: 0,
        error: null,
      });
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Could not start video analysis.",
      );
    } finally {
      setBusy(false);
    }
  };

  const stopLiveSession = useCallback(() => {
    const socket = socketRef.current;
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: "stop" }));
    } else {
      socket?.close();
    }
    setLiveRunning(false);
    videoRef.current?.pause();
    cameraStream?.getTracks().forEach((track) => track.stop());
    cameraStreamRef.current = null;
    setCameraStream(null);
  }, [cameraStream]);

  const sendLiveFrame = useCallback(async (
    blob: Blob,
    timestamp: number,
    width: number,
    height: number,
  ) => {
    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN || !sessionIdRef.current) {
      return;
    }
    const bytes = await blob.arrayBuffer();
    const responseReceived = new Promise<void>((resolve, reject) => {
      const timeout = window.setTimeout(() => {
        pendingFrameRef.current = null;
        reject(new Error("Live detection is taking too long. Check the backend."));
      }, 60000);
      pendingFrameRef.current = () => {
        window.clearTimeout(timeout);
        resolve();
      };
    });
    const sourceTimestamp = sourceModeRef.current === "camera"
      ? (performance.now() - sessionStartedAtRef.current) / 1000
      : timestamp;
    socket.send(JSON.stringify({
      type: "frame",
      timestamp: sourceTimestamp,
      width,
      height,
    }));
    socket.send(bytes);
    await responseReceived;
  }, []);

  const reportLiveError = useCallback((streamError: Error) => {
    setError(streamError.message);
  }, []);

  const changeSourceMode = (mode: SourceMode) => {
    if (mode === sourceMode || liveRunning) return;
    cameraStream?.getTracks().forEach((track) => track.stop());
    cameraStreamRef.current = null;
    setCameraStream(null);
    setSourceMode(mode);
    sourceModeRef.current = mode;
    setResult(null);
    setJob(null);
    setLiveSummary(null);
    setLiveBoxes([]);
    setError("");
  };

  const selectHistoryJob = async (item: Job) => {
    setError("");
    setFile(null);
    setResult(null);
    setLiveSummary(null);
    setLiveBoxes([]);
    cameraStream?.getTracks().forEach((track) => track.stop());
    cameraStreamRef.current = null;
    setCameraStream(null);
    setJob(item);
    if (item.status !== "completed") return;
    try {
      const response = await fetch(`${API_URL}/api/jobs/${item.id}/result`);
      if (!response.ok) throw new Error("Could not load saved results.");
      setResult((await response.json()) as JobResult);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Could not load saved results.",
      );
    }
  };

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="PondWatch home">
          <span className="brand-mark">P</span>
          <span>
            <strong>PondWatch</strong>
            <small>WATER QUALITY MONITORING</small>
          </span>
        </a>
        <div className="topbar-right">
          <span className={`api-indicator ${apiUnavailable ? "offline" : ""}`} />
          <span>{apiUnavailable ? "Connecting to API" : "Local system"}</span>
          <span className="avatar">PW</span>
        </div>
      </header>

      <section className="page-heading">
        <div>
          <p className="eyebrow">OVERVIEW / VIDEO ANALYSIS</p>
          <h1>Pond monitoring</h1>
          <p className="subheading">
            Detect and review floating waste in your pond footage.
          </p>
        </div>
        <div className="date-chip">
          <span className="pulse-dot" />
          LOCAL ANALYSIS
        </div>
      </section>

      <section className="metric-grid" aria-label="Detection summary">
        <article className="metric-card">
          <div className="metric-icon aqua">▧</div>
          <div>
            <span className="metric-label">
              {job?.summary?.count_mode === "frame_detections"
                ? "FRAME DETECTIONS"
                : "CONFIRMED OBJECTS"}
            </span>
            <strong>
              {liveSummary?.detection_count ??
                job?.summary?.detection_count ??
                result?.detection_count ??
                "—"}
            </strong>
            <small>
              {liveRunning
                ? "Updating in real time"
                : job?.status === "completed"
                  ? "In this analysis"
                  : "Start video or camera detection"}
            </small>
          </div>
        </article>
        <article className="metric-card">
          <div className="metric-icon green">◷</div>
          <div>
            <span className="metric-label">FRAMES WITH WASTE</span>
            <strong>
              {liveSummary?.frames_with_detections ??
                job?.summary?.frames_with_detections ??
                result?.frames_with_detections ??
                "—"}
            </strong>
            <small>Frames containing at least one detection</small>
          </div>
        </article>
        <article className="metric-card">
          <div className="metric-icon gold">◎</div>
          <div>
            <span className="metric-label">ACTIVE MODEL</span>
            <strong className="metric-model">
              {job?.model_label ?? selectedModel?.label ?? "Unavailable"}
            </strong>
            <small>
              Confidence threshold {Math.round((job?.confidence ?? confidence) * 100)}%
            </small>
          </div>
        </article>
      </section>

      <div className="content-grid">
        <section className="panel analysis-panel">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">ANALYSIS WORKSPACE</p>
              <h2>{sourceMode === "camera" ? "Real-time detection" : "Video analysis"}</h2>
            </div>
            {job && <span className={`status-pill ${job.status}`}>{job.status}</span>}
          </div>

          <div className="source-tabs" role="tablist" aria-label="Detection source">
            <button
              className={sourceMode === "upload" ? "active" : ""}
              role="tab"
              aria-selected={sourceMode === "upload"}
              onClick={() => changeSourceMode("upload")}
              disabled={
                liveRunning ||
                busy ||
                job?.status === "queued" ||
                job?.status === "processing"
              }
            >
              Video upload
            </button>
            <button
              className={sourceMode === "camera" ? "active" : ""}
              role="tab"
              aria-selected={sourceMode === "camera"}
              onClick={() => changeSourceMode("camera")}
              disabled={
                liveRunning ||
                busy ||
                job?.status === "queued" ||
                job?.status === "processing"
              }
            >
              Live camera
            </button>
          </div>

          {sourceMode === "upload" && !file && !result ? (
            <label
              className={`dropzone ${dragging ? "dragging" : ""}`}
              onDragOver={(event) => {
                event.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(event) => {
                event.preventDefault();
                setDragging(false);
                chooseFile(event.dataTransfer.files[0]);
              }}
            >
              <input
                type="file"
                accept="video/mp4,video/quicktime,video/x-msvideo,video/x-matroska"
                onChange={(event) => chooseFile(event.target.files?.[0])}
              />
              <span className="upload-icon">↑</span>
              <strong>Drop a video here to start</strong>
              <span>or <span className="browse-link">browse files</span></span>
              <small>MP4, MOV, AVI, MKV · up to 200 MB</small>
            </label>
          ) : sourceMode === "upload" && file && videoUrl ? (
            <LivePreview
              ref={videoRef}
              sourceMode="upload"
              fileName={file.name}
              videoUrl={videoUrl}
              liveEnabled={false}
              boxes={[]}
              result={result}
              onFrame={sendLiveFrame}
              onEnded={ignoreVideoEnd}
              onError={reportLiveError}
            />
          ) : sourceMode === "camera" && cameraStream ? (
            <LivePreview
              ref={videoRef}
              sourceMode="camera"
              cameraStream={cameraStream}
              liveEnabled={liveRunning}
              boxes={liveBoxes}
              onFrame={sendLiveFrame}
              onEnded={stopLiveSession}
              onError={reportLiveError}
            />
          ) : sourceMode === "camera" && !result ? (
            <div className="camera-idle">
              <span className="camera-idle-icon">◉</span>
              <strong>Live camera detection</strong>
              <p>Start your camera to stream frames to the selected YOLO model.</p>
              <small>Camera permission is requested only when you start detection.</small>
            </div>
          ) : (
            <div className="history-result">
              <span className="history-result-icon">✓</span>
              <div>
                <strong>{sourceMode === "camera" ? "Camera session saved" : "Saved analysis loaded"}</strong>
                <p>
                  {sourceMode === "camera"
                    ? "The camera stream has stopped. Start it again for another live session."
                    : "Upload the source video again to replay its detection overlay."}
                </p>
              </div>
            </div>
          )}

          {liveRunning && (
            <div className="progress-area">
              <div className="progress-copy">
                <span>
                  Live inference · {liveSummary?.frame_count ?? 0} frames processed ·
                  {" "}{liveSummary?.frames_with_detections ?? 0} with detections
                </span>
                <span>{liveSummary?.detection_count ?? 0} confirmed</span>
              </div>
              <div className="live-indicator"><span /></div>
            </div>
          )}

          {sourceMode === "upload" &&
            (job?.status === "queued" || job?.status === "processing") && (
              <div className="progress-area">
                <div className="progress-copy">
                  <span>{job.status === "queued" ? "Video analysis queued" : "Analyzing video"}</span>
                  <span>{Math.round(job.progress * 100)}%</span>
                </div>
                <div className="progress-track">
                  <span style={{ width: `${Math.round(job.progress * 100)}%` }} />
                </div>
              </div>
            )}

          {error && <div className="error-banner" role="alert">{error}</div>}

          <div className="control-row">
            <label className="select-control">
              <span>MODEL</span>
              <select
                value={modelId}
                onChange={(event) => setModelId(event.target.value)}
                disabled={availableModels.length === 0 || busy || liveRunning}
              >
                {models.map((model) => (
                  <option key={model.id} value={model.id} disabled={!model.available}>
                    {model.label}{model.available ? "" : " · weights missing"}
                  </option>
                ))}
                {models.length === 0 && <option value="main">Loading models…</option>}
              </select>
            </label>
            <label className="confidence-control">
              <span>MIN CONFIDENCE <strong>{Math.round(confidence * 100)}%</strong></span>
              <input
                type="range"
                min="10"
                max="90"
                value={Math.round(confidence * 100)}
                onChange={(event) => setConfidence(Number(event.target.value) / 100)}
                disabled={busy || liveRunning}
              />
            </label>
            <button
              className="primary-button"
              onClick={() => {
                if (sourceMode === "camera") {
                  if (liveRunning) stopLiveSession();
                  else void startLiveSession();
                } else {
                  void submitVideo();
                }
              }}
              disabled={
                !selectedModel?.available ||
                busy ||
                (sourceMode === "upload" &&
                  (!file || job?.status === "queued" || job?.status === "processing"))
              }
            >
              {liveRunning
                ? "Stop live detection"
                : busy
                  ? sourceMode === "camera" ? "Connecting…" : "Uploading…"
                  : sourceMode === "camera"
                    ? "Start camera detection"
                    : job?.status === "processing"
                      ? "Analyzing video…"
                      : job?.status === "queued"
                        ? "Video queued…"
                        : "Analyze video"}
              <span aria-hidden="true">{liveRunning ? "■" : "→"}</span>
            </button>
          </div>
        </section>

        <aside className="panel breakdown-panel">
          <div className="panel-heading compact">
            <div>
              <p className="eyebrow">THIS ANALYSIS</p>
              <h2>Class breakdown</h2>
            </div>
          </div>
          {liveSummary || result ? (
            <div className="breakdown-list">
              {Object.entries(liveSummary?.counts_by_class ?? result?.counts_by_class ?? {}).length ? (
                Object.entries(liveSummary?.counts_by_class ?? result?.counts_by_class ?? {})
                  .sort(([, first], [, second]) => second - first)
                  .map(([className, count], index) => (
                    <div className="breakdown-item" key={className}>
                      <span className={`class-dot class-${index % 5}`} />
                      <span className="class-name">{className}</span>
                      <strong>{count}</strong>
                      <div className="bar-track">
                        <span
                          style={{
                            width: `${
                              (count /
                                (liveSummary?.detection_count ??
                                  result?.detection_count ??
                                  1)) *
                              100
                            }%`,
                          }}
                        />
                      </div>
                    </div>
                  ))
              ) : (
                <p className="empty-copy">
                  {liveRunning
                    ? "Waiting for confirmed objects in this stream."
                    : "No objects were detected in this analysis."}
                </p>
              )}
            </div>
          ) : (
            <div className="empty-state">
              <span className="empty-symbol">⌁</span>
              <strong>Nothing to show yet</strong>
              <p>Run a video analysis to see detections by class.</p>
            </div>
          )}
          {(liveSummary || result) && (
            <div className="result-footnote">
              {liveRunning
                ? "Counts update as confirmed tracks arrive (4 detections within 8 frames)."
                : result?.count_mode === "confirmed_tracks"
                  ? "Each object is counted once after appearing in at least 4 of 8 frames."
                  : "Legacy results may count the same object on multiple frames."}
              {result && (
                <>
                  <br />
                  {result.width} × {result.height} px <span>·</span> {result.frame_count} frames
                  {result.frames_truncated && " · Recent frames only"}
                </>
              )}
            </div>
          )}
        </aside>
      </div>

      <section className="panel history-panel">
        <div className="panel-heading compact">
          <div>
            <p className="eyebrow">RECENT ACTIVITY</p>
            <h2>Analysis history</h2>
          </div>
          <button className="text-button" onClick={() => void refreshHistory()}>
            Refresh <span aria-hidden="true">↻</span>
          </button>
        </div>
        {history.length ? (
          <div className="history-table-wrap">
            <table>
              <thead>
                <tr>
                  <th>MODEL</th>
                  <th>DATE</th>
                  <th>COUNT</th>
                  <th>STATUS</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {history.map((item) => (
                  <tr key={item.id}>
                    <td><span className="table-model-dot" />{item.model_label}</td>
                    <td>{formatDate(item.created_at)}</td>
                    <td
                      title={
                        item.summary?.count_mode === "frame_detections"
                          ? "Legacy per-frame detections; the same object may be counted repeatedly."
                          : "Unique tracks confirmed across multiple frames."
                      }
                    >
                      {item.summary?.detection_count ?? "—"}
                    </td>
                    <td><span className={`status-pill ${item.status}`}>{item.status}</span></td>
                    <td>
                      <button className="view-button" onClick={() => void selectHistoryJob(item)}>
                        View
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="history-empty">Your completed video analyses will appear here.</p>
        )}
      </section>
      <footer>
        <span className="footer-mark">P</span>
        <span>PondWatch</span>
        <span className="footer-separator">·</span>
        <span>Local inference dashboard</span>
        <span className="footer-right">Models run on your machine</span>
      </footer>
    </main>
  );
}

const LivePreview = forwardRef<HTMLVideoElement, {
  sourceMode: SourceMode;
  fileName?: string;
  videoUrl?: string;
  cameraStream?: MediaStream | null;
  liveEnabled: boolean;
  boxes: DetectionBox[];
  result?: JobResult | null;
  onFrame: (blob: Blob, timestamp: number, width: number, height: number) => Promise<void>;
  onEnded: () => void;
  onError: (error: Error) => void;
}>(function LivePreview(
  {
    sourceMode,
    fileName,
    videoUrl,
    cameraStream,
    liveEnabled,
    boxes,
    result,
    onFrame,
    onEnded,
    onError,
  },
  videoRef,
) {
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement>(null);
  const localVideoRef = useRef<HTMLVideoElement>(null);
  const liveEnabledRef = useRef(liveEnabled);
  const onFrameRef = useRef(onFrame);

  useImperativeHandle(videoRef, () => {
    if (!localVideoRef.current) throw new Error("Video preview is not mounted.");
    return localVideoRef.current;
  }, []);

  useEffect(() => {
    liveEnabledRef.current = liveEnabled;
    onFrameRef.current = onFrame;
  }, [liveEnabled, onFrame]);

  useEffect(() => {
    const video = localVideoRef.current;
    if (!video || !cameraStream) return;
    video.srcObject = cameraStream;
    void video.play().catch(() => undefined);
    return () => {
      if (video.srcObject === cameraStream) video.srcObject = null;
    };
  }, [cameraStream]);

  const drawOverlay = useCallback(() => {
    const video = localVideoRef.current;
    const canvas = overlayCanvasRef.current;
    const context = canvas?.getContext("2d");
    if (!video || !canvas || !context || !video.videoWidth) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    context.clearRect(0, 0, canvas.width, canvas.height);

    let visibleBoxes = liveEnabled ? boxes : [];
    if (!liveEnabled && result && sourceMode === "upload") {
      let closestFrame: DetectionFrame | undefined;
      let closestDelta = Number.POSITIVE_INFINITY;
      for (const frame of result.frames) {
        const delta = Math.abs(frame.timestamp - video.currentTime);
        if (delta < closestDelta) {
          closestFrame = frame;
          closestDelta = delta;
        }
      }
      if (closestFrame && closestDelta < 1) visibleBoxes = closestFrame.boxes;
    }

    context.lineWidth = Math.max(2, canvas.width / 500);
    context.font = `${Math.max(14, canvas.width / 55)}px Inter, sans-serif`;
    for (const box of visibleBoxes) {
      const boxWidth = box.x2 - box.x1;
      const boxHeight = box.y2 - box.y1;
      context.strokeStyle = box.confirmed ? "#56e0b0" : "#e4a96b";
      context.fillStyle = box.confirmed
        ? "rgba(12, 24, 25, 0.82)"
        : "rgba(35, 25, 11, 0.82)";
      context.strokeRect(box.x1, box.y1, boxWidth, boxHeight);
      const trackLabel = box.track_id === undefined ? "" : `#${box.track_id} `;
      const label = `${trackLabel}${box.class}  ${(box.confidence * 100).toFixed(0)}%`;
      const labelWidth = context.measureText(label).width + 16;
      const labelY = Math.max(0, box.y1 - 28);
      context.fillRect(box.x1, labelY, labelWidth, 26);
      context.fillStyle = "#e9fff7";
      context.fillText(label, box.x1 + 8, labelY + 18);
    }
  }, [boxes, liveEnabled, result, sourceMode]);

  useEffect(() => {
    const video = localVideoRef.current;
    if (!video) return;
    let animationFrame = 0;
    let lastSentAt = 0;
    let sending = false;
    let stopped = false;

    const schedule = () => {
      if (!stopped && !video.paused && !video.ended) {
        animationFrame = window.requestAnimationFrame(tick);
      }
    };
    const tick = async (now: number) => {
      drawOverlay();
      if (
        liveEnabledRef.current &&
        !sending &&
        video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
        now - lastSentAt >= FRAME_INTERVAL_MS
      ) {
        const captureCanvas = captureCanvasRef.current;
        const context = captureCanvas?.getContext("2d");
        if (captureCanvas && context && video.videoWidth) {
          sending = true;
          lastSentAt = now;
          const scale = Math.min(1, MAX_CAPTURE_WIDTH / video.videoWidth);
          const width = Math.max(1, Math.round(video.videoWidth * scale));
          const height = Math.max(1, Math.round(video.videoHeight * scale));
          captureCanvas.width = width;
          captureCanvas.height = height;
          context.drawImage(video, 0, 0, width, height);
          try {
            const blob = await new Promise<Blob>((resolve, reject) => {
              captureCanvas.toBlob(
                (captured) => captured
                  ? resolve(captured)
                  : reject(new Error("Could not encode the video frame.")),
                "image/jpeg",
                0.78,
              );
            });
            await onFrameRef.current(
              blob,
              sourceMode === "upload"
                ? video.currentTime
                : performance.now() / 1000,
              video.videoWidth,
              video.videoHeight,
            );
          } catch (error) {
            onError(error instanceof Error ? error : new Error("Live frame processing failed."));
            onEnded();
          } finally {
            sending = false;
          }
        }
      }
      schedule();
    };
    const start = () => {
      stopped = false;
      schedule();
    };
    const stop = () => {
      stopped = true;
      window.cancelAnimationFrame(animationFrame);
    };
    const ended = () => onEnded();

    video.addEventListener("play", start);
    video.addEventListener("pause", stop);
    video.addEventListener("ended", ended);
    video.addEventListener("loadedmetadata", drawOverlay);
    video.addEventListener("timeupdate", drawOverlay);
    video.addEventListener("seeked", drawOverlay);
    drawOverlay();
    if (!video.paused) start();
    return () => {
      stop();
      video.removeEventListener("play", start);
      video.removeEventListener("pause", stop);
      video.removeEventListener("ended", ended);
      video.removeEventListener("loadedmetadata", drawOverlay);
      video.removeEventListener("timeupdate", drawOverlay);
      video.removeEventListener("seeked", drawOverlay);
    };
  }, [drawOverlay, onEnded, onError, sourceMode]);

  return (
    <div className="video-result">
      <div className="video-title">
        <span className="file-icon">{sourceMode === "camera" ? "◉" : "▣"}</span>
        <strong title={fileName}>
          {sourceMode === "camera" ? "Live camera" : fileName}
        </strong>
        {liveEnabled && <span className="overlay-tag"><span /> LIVE DETECTION</span>}
        {!liveEnabled && result && <span className="overlay-tag"><span /> ANALYSIS READY</span>}
      </div>
      <div className="video-stage">
        <div className="video-frame">
          <video
            ref={localVideoRef}
            src={videoUrl}
            controls={sourceMode === "upload"}
            autoPlay={sourceMode === "camera"}
            muted
            playsInline
          />
          <canvas ref={overlayCanvasRef} aria-hidden="true" />
        </div>
        {!liveEnabled && !result && (
          <div className="video-hint">
            <span className="play-hint">▶</span>
            <span>
              {sourceMode === "camera"
                ? "Start camera detection to see live object boxes"
                : "Run analysis to see detection boxes"}
            </span>
          </div>
        )}
      </div>
      <canvas ref={captureCanvasRef} className="capture-canvas" aria-hidden="true" />
      <p className="video-help">
        {liveEnabled
          ? "Live boxes appear as frames are analyzed. Pause or stop to end the session."
          : result
            ? "The completed upload shows its detections along the video timeline."
            : sourceMode === "camera"
              ? "Start camera detection to see live object boxes."
              : "Run the analysis to generate detection boxes."}
      </p>
    </div>
  );
});

export default App;
