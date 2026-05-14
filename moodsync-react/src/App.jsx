import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Brain,
  Camera,
  CheckCircle2,
  CircleAlert,
  FileAudio,
  Film,
  MessageCircle,
  RefreshCw,
  Send,
  Sparkles,
  Upload,
  Video,
  VideoOff,
} from "lucide-react";
import {
  analyzeAudioEmotion,
  analyzeVisual,
  analyzeVideoEmotion,
  apiFusionToState,
  apiTextToState,
  apiVisualToState,
  respondWithModels,
} from "./apiClient.js";

const EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"];
const VISUAL_LABELS = {
  anger: "Angry",
  disgust: "Disgusted",
  fear: "Fearful",
  joy: "Happy",
  neutral: "Neutral",
  sadness: "Sad",
  surprise: "Surprised",
};
const NEGATIVE = new Set(["anger", "disgust", "fear", "sadness"]);
const POSITIVE = new Set(["joy"]);

const COLORS = {
  anger: "#d94848",
  disgust: "#7a5ab7",
  fear: "#d98932",
  joy: "#d3a91e",
  neutral: "#72808f",
  sadness: "#3378b8",
  surprise: "#2b9c72",
};

const TEXT_LEXICON = {
  anger: ["angry", "mad", "annoyed", "furious", "irritated", "hate", "unfair", "frustrated"],
  disgust: ["gross", "disgusted", "awful", "sick", "repulsed", "nasty"],
  fear: ["afraid", "anxious", "scared", "worried", "panic", "nervous", "terrified"],
  joy: ["happy", "great", "excited", "good", "amazing", "fine", "glad", "proud", "love"],
  sadness: ["sad", "tired", "lonely", "down", "hurt", "empty", "cry", "bad", "upset"],
  surprise: ["surprised", "shocked", "unexpected", "wow", "suddenly", "can't believe"],
};

const OPENING_QUESTIONS = {
  anger: "You look tense, like something is pressing on you. What feels unfair right now?",
  disgust: "Something seems uncomfortable or off. What has been bothering you today?",
  fear: "You seem a little uneasy. What is your mind trying to prepare for?",
  joy: "You seem brighter right now. What is giving you that lift today?",
  neutral: "You seem fairly steady. What is your mind resting on at the moment?",
  sadness: "You seem a bit weighed down. What has felt heavy lately?",
  surprise: "You look caught by something. What changed or stood out to you?",
};

const FALLBACK_QUESTIONS = {
  strong_mismatch_probe: [
    "Your words sound okay, but your expression seems heavier. What feels hardest to say plainly?",
    "Part of you says things are fine, but another part seems tense. What is underneath that?",
    "I notice a gap between your words and expression. Which part should we pay attention to?",
  ],
  possible_mismatch_clarify: [
    "I might be reading this wrong, but what part of that feels complicated?",
    "How close does that answer feel to what is actually going on inside?",
    "What would make your words and your feeling line up more clearly?",
  ],
  distress_support: [
    "What has been the hardest part of carrying this today?",
    "What do you most want someone to understand about this?",
    "What feels most urgent for you to get off your chest?",
  ],
  positive_reinforcement: [
    "What is the best part of that feeling for you?",
    "What part of this good feeling do you want to hold onto?",
    "Who or what helped create this brighter feeling?",
  ],
  exploratory_neutral: [
    "What has been taking most of your attention today?",
    "If your mood had a headline right now, what would it be?",
    "What is one small thing you have noticed about yourself today?",
  ],
  general_checkin: [
    "What feels most important to name first?",
    "Where would you like to begin with that feeling?",
    "What would feel useful to explore for a minute?",
  ],
};

const QUICK_REPLIES = [
  "I am fine, everything is great and I feel happy today.",
  "I feel tired and a little overwhelmed.",
  "Honestly, I am not sure what I feel yet.",
];

function blankScores(value = 1 / EMOTIONS.length) {
  return Object.fromEntries(EMOTIONS.map((emotion) => [emotion, value]));
}

function normalizeScores(scores) {
  const total = EMOTIONS.reduce((sum, emotion) => sum + Math.max(scores[emotion] || 0, 0), 0) || 1;
  return Object.fromEntries(EMOTIONS.map((emotion) => [emotion, (scores[emotion] || 0) / total]));
}

function scoresForEmotion(label, confidence = 0.72) {
  const rest = (1 - confidence) / (EMOTIONS.length - 1);
  return normalizeScores(Object.fromEntries(EMOTIONS.map((emotion) => [emotion, emotion === label ? confidence : rest])));
}

function dominant(scores) {
  return EMOTIONS.reduce((best, emotion) => (scores[emotion] > scores[best] ? emotion : best), EMOTIONS[0]);
}

function percent(value) {
  return `${Math.round(value * 100)}%`;
}

function analyzePixels(imageData, overrideEmotion) {
  if (overrideEmotion !== "auto") {
    const confidence = overrideEmotion === "neutral" ? 0.62 : 0.74;
    const scores = scoresForEmotion(overrideEmotion, confidence);
    return {
      label: overrideEmotion,
      confidence: scores[overrideEmotion],
      scores,
      faceDetected: true,
    };
  }

  let brightness = 0;
  let warmth = 0;
  let contrast = 0;
  const data = imageData.data;
  const stride = 16;
  let samples = 0;

  for (let i = 0; i < data.length; i += 4 * stride) {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    const y = (r + g + b) / 765;
    brightness += y;
    warmth += (r - b) / 255;
    contrast += Math.abs(y - 0.5);
    samples += 1;
  }

  brightness /= samples || 1;
  warmth /= samples || 1;
  contrast /= samples || 1;

  let label = "neutral";
  if (contrast > 0.24) label = "surprise";
  else if (brightness > 0.63 && warmth > -0.05) label = "joy";
  else if (brightness < 0.31 && warmth < 0.03) label = "sadness";
  else if (warmth > 0.18) label = "anger";
  else if (warmth < -0.15) label = "fear";

  const confidence = Math.min(0.84, Math.max(0.52, 0.52 + contrast + Math.abs(warmth) * 0.35));
  const scores = scoresForEmotion(label, confidence);
  return { label, confidence: scores[label], scores, faceDetected: true };
}

function analyzeText(text) {
  const lower = text.toLowerCase();
  const raw = blankScores(0.04);
  raw.neutral = 0.16;

  for (const [emotion, words] of Object.entries(TEXT_LEXICON)) {
    for (const word of words) {
      if (lower.includes(word)) raw[emotion] += 0.22;
    }
  }

  if (/[!?]{2,}/.test(text)) raw.surprise += 0.16;
  if (lower.includes("fine") || lower.includes("okay") || lower.includes("nothing")) raw.neutral += 0.18;
  if (text.trim().split(/\s+/).length < 4) raw.neutral += 0.12;

  const emotionScores = normalizeScores(raw);
  const label = dominant(emotionScores);
  const positive = emotionScores.joy + emotionScores.surprise * 0.25 + (lower.includes("fine") ? 0.1 : 0);
  const negative = emotionScores.anger + emotionScores.disgust + emotionScores.fear + emotionScores.sadness;
  const sentimentLabel = positive >= negative ? "POSITIVE" : "NEGATIVE";
  const sentimentConfidence = Math.min(0.96, Math.max(0.56, Math.abs(positive - negative) + 0.54));

  return {
    label,
    confidence: emotionScores[label],
    emotionScores,
    sentimentLabel,
    sentimentConfidence,
  };
}

function cosineSimilarity(a, b) {
  let dot = 0;
  let aMag = 0;
  let bMag = 0;
  for (const emotion of EMOTIONS) {
    dot += a[emotion] * b[emotion];
    aMag += a[emotion] ** 2;
    bMag += b[emotion] ** 2;
  }
  return dot / (Math.sqrt(aMag) * Math.sqrt(bMag) || 1);
}

function fuseResults(visual, text, visualWeight, strategy) {
  if (!visual || !text) return null;

  const textWeight = 1 - visualWeight;
  const fusedRaw = {};
  for (const emotion of EMOTIONS) {
    const weighted = visualWeight * visual.scores[emotion] + textWeight * text.emotionScores[emotion];
    const learnedNudge = strategy === "learned" && emotion === text.label ? 0.025 : 0;
    fusedRaw[emotion] = weighted + learnedNudge;
  }
  const fusedScores = normalizeScores(fusedRaw);
  const fusedLabel = dominant(fusedScores);
  const visualNegative = [...NEGATIVE].reduce((sum, emotion) => sum + visual.scores[emotion], 0);
  const visualPositive = [...POSITIVE].reduce((sum, emotion) => sum + visual.scores[emotion], 0);
  const textNegative = [...NEGATIVE].reduce((sum, emotion) => sum + text.emotionScores[emotion], 0);

  let mismatchConfidence = 0;
  if (visualNegative > 0.4 && text.sentimentLabel === "POSITIVE" && text.sentimentConfidence > 0.6) {
    mismatchConfidence = visualNegative * text.sentimentConfidence;
  } else if (visualPositive > 0.4 && text.sentimentLabel === "NEGATIVE" && text.sentimentConfidence > 0.6) {
    mismatchConfidence = visualPositive * text.sentimentConfidence;
  } else if (visual.label !== text.label && visual.confidence > 0.55 && text.confidence > 0.45) {
    mismatchConfidence = Math.min(0.84, Math.abs(visual.confidence - text.confidence) + textNegative * 0.45);
  }

  const congruence = cosineSimilarity(visual.scores, text.emotionScores);
  const mismatchDetected = mismatchConfidence >= 0.42 || congruence < 0.38;
  const strategyUsed = chooseStrategy(fusedLabel, mismatchDetected, mismatchConfidence);

  return {
    label: fusedLabel,
    confidence: fusedScores[fusedLabel],
    scores: fusedScores,
    mismatchDetected,
    mismatchConfidence,
    congruence,
    visualDominant: visual.label,
    textDominant: text.label,
    textSentiment: text.sentimentLabel,
    strategyUsed,
    contextSummary: mismatchDetected
      ? `Visual ${visual.label} and text ${text.label}/${text.sentimentLabel.toLowerCase()} are not fully aligned.`
      : `Visual and text signals converge toward ${fusedLabel}.`,
  };
}

function chooseStrategy(label, mismatch, mismatchConfidence) {
  if (mismatch && mismatchConfidence > 0.7) return "strong_mismatch_probe";
  if (mismatch && mismatchConfidence > 0.4) return "possible_mismatch_clarify";
  if (["anger", "fear", "sadness"].includes(label)) return "distress_support";
  if (label === "joy") return "positive_reinforcement";
  if (label === "neutral") return "exploratory_neutral";
  return "general_checkin";
}

function questionForFusion(fusion, turnCount) {
  const bank = FALLBACK_QUESTIONS[fusion.strategyUsed] || FALLBACK_QUESTIONS.general_checkin;
  return bank[turnCount % bank.length];
}

function formatBytes(bytes = 0) {
  if (!bytes) return "0 KB";
  const units = ["B", "KB", "MB", "GB"];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / 1024 ** index).toFixed(index === 0 ? 0 : 1)} ${units[index]}`;
}

function inferEmotionFromFilename(name = "") {
  const lower = name.toLowerCase();
  const hints = [
    ["happy", "joy"],
    ["joy", "joy"],
    ["smile", "joy"],
    ["sad", "sadness"],
    ["cry", "sadness"],
    ["angry", "anger"],
    ["mad", "anger"],
    ["fear", "fear"],
    ["scared", "fear"],
    ["surprise", "surprise"],
    ["neutral", "neutral"],
  ];
  return hints.find(([needle]) => lower.includes(needle))?.[1] || "neutral";
}

function fallbackMediaResult(file, modality, errorMessage) {
  const label = inferEmotionFromFilename(file?.name);
  const confidence = label === "neutral" ? 0.62 : 0.72;
  const scores = scoresForEmotion(label, confidence);
  return {
    modality,
    filename: file?.name || `${modality} upload`,
    model: "browser demo fallback",
    mode: "demo",
    emotionLabel: label,
    confidence: scores[label],
    scores,
    warning: `Upload API unavailable, using filename-based demo scoring. ${errorMessage}`,
    metadata: {},
  };
}

function capturePlaceholder() {
  const canvas = document.createElement("canvas");
  canvas.width = 960;
  canvas.height = 540;
  const ctx = canvas.getContext("2d");
  const gradient = ctx.createLinearGradient(0, 0, 960, 540);
  gradient.addColorStop(0, "#e8eef2");
  gradient.addColorStop(0.55, "#d7e7de");
  gradient.addColorStop(1, "#f4d9c6");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 960, 540);
  ctx.fillStyle = "#22313f";
  ctx.beginPath();
  ctx.arc(480, 240, 96, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#31485e";
  ctx.beginPath();
  ctx.ellipse(480, 455, 180, 132, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#f7efe8";
  ctx.beginPath();
  ctx.arc(445, 225, 9, 0, Math.PI * 2);
  ctx.arc(515, 225, 9, 0, Math.PI * 2);
  ctx.fill();
  return canvas.toDataURL("image/png");
}

function canvasToBlob(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("Could not encode camera frame."));
    }, "image/png");
  });
}

function StatusPill({ ok, label, value }) {
  return (
    <div className="status-pill">
      {ok ? <CheckCircle2 size={16} /> : <CircleAlert size={16} />}
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function EmotionBars({ scores, compact = false }) {
  return (
    <div className={compact ? "bars compact" : "bars"}>
      {EMOTIONS.map((emotion) => (
        <div className="bar-row" key={emotion}>
          <span>{emotion}</span>
          <div className="bar-track">
            <div
              className="bar-fill"
              style={{ width: percent(scores?.[emotion] || 0), background: COLORS[emotion] }}
            />
          </div>
          <b>{percent(scores?.[emotion] || 0)}</b>
        </div>
      ))}
    </div>
  );
}

function TimelineChart({ data }) {
  if (!data.length) {
    return <div className="empty-state">No turns yet</div>;
  }

  const width = 270;
  const height = 120;
  const pad = 12;
  const points = data.map((item, index) => {
    const x = pad + (index / Math.max(data.length - 1, 1)) * (width - pad * 2);
    const y = pad + (1 - item.confidence) * (height - pad * 2);
    return `${x},${y}`;
  });

  return (
    <svg className="timeline" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Emotion timeline">
      <path d={`M${points.join(" L")}`} fill="none" stroke="#2b6f79" strokeWidth="3" />
      {data.map((item, index) => {
        const [x, y] = points[index].split(",").map(Number);
        return <circle key={`${item.turn}-${index}`} cx={x} cy={y} r="5" fill={COLORS[item.label] || "#2b6f79"} />;
      })}
    </svg>
  );
}

function ModalityTile({ title, label, confidence }) {
  return (
    <div className="modality-tile">
      <div>
        <span>{title}</span>
        <strong>{label}</strong>
      </div>
      <small>{percent(confidence || 0)}</small>
    </div>
  );
}

function UploadEmotionModule({ title, subtitle, icon, accept, file, result, busy, onFileChange, onAnalyze }) {
  const label = result?.emotionLabel || "waiting";
  const scores = result?.scores || blankScores(0);

  return (
    <div className="panel upload-panel">
      <div className="panel-heading">
        <div>
          <span>{subtitle}</span>
          <h3>{title}</h3>
        </div>
        {icon}
      </div>

      <label className="upload-drop">
        <Upload size={22} />
        <strong>{file ? file.name : "Choose file"}</strong>
        <span>{file ? formatBytes(file.size) : "Upload media for independent emotion detection"}</span>
        <input type="file" accept={accept} onChange={onFileChange} />
      </label>

      <button className="primary full-width" onClick={onAnalyze} disabled={!file || busy}>
        {busy ? "Analyzing..." : "Detect Emotion"}
      </button>

      <div className="result-callout">
        <span>Detected</span>
        <strong>{label}</strong>
        <small>{result ? percent(result.confidence) : "0%"}</small>
      </div>

      <div className="media-meta">
        <span>{result?.mode === "real" ? "Hugging Face" : "Demo"}</span>
        <strong>{result?.model || "No model loaded yet"}</strong>
      </div>

      {result?.warning ? <p className="inline-alert">{result.warning}</p> : null}

      <EmotionBars scores={scores} compact />
    </div>
  );
}

export default function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [demoEmotion, setDemoEmotion] = useState("auto");
  const [visualWeight, setVisualWeight] = useState(0.55);
  const [fusionStrategy, setFusionStrategy] = useState("simple");
  const [visualResult, setVisualResult] = useState(null);
  const [capturedImage, setCapturedImage] = useState("");
  const [textResult, setTextResult] = useState(null);
  const [fusionResult, setFusionResult] = useState(null);
  const [message, setMessage] = useState("");
  const [history, setHistory] = useState([]);
  const [timeline, setTimeline] = useState([]);
  const [apiMode, setApiMode] = useState("real");
  const [apiNotice, setApiNotice] = useState("");
  const [audioFile, setAudioFile] = useState(null);
  const [audioResult, setAudioResult] = useState(null);
  const [audioBusy, setAudioBusy] = useState(false);
  const [videoFile, setVideoFile] = useState(null);
  const [videoResult, setVideoResult] = useState(null);
  const [videoBusy, setVideoBusy] = useState(false);

  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  useEffect(() => {
    if (!cameraActive || !videoRef.current || !streamRef.current) return;

    const video = videoRef.current;
    video.srcObject = streamRef.current;
    video.play().catch(() => {
      setCameraError("Camera started, but video playback was blocked. Try Capture or restart the camera.");
    });
  }, [cameraActive]);

  const textWeight = useMemo(() => 1 - visualWeight, [visualWeight]);

  async function startCamera() {
    setCameraError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 1280, height: 720, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      setCameraActive(true);
    } catch (error) {
      setCameraError("Camera unavailable. Demo capture is ready.");
      setCameraActive(false);
    }
  }

  function stopCamera() {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    setCameraActive(false);
  }

  function completeVisualCaptureFromResult(imageUrl, nextVisual, openingQuestion) {
    const opening = openingQuestion || OPENING_QUESTIONS[nextVisual.label];

    setCapturedImage(imageUrl);
    setVisualResult(nextVisual);
    setTextResult(null);
    setFusionResult(null);
    setHistory((current) => [
      ...current,
      {
        role: "assistant",
        content: opening,
        isOpening: true,
        emotionState: { label: nextVisual.label, mismatch: false },
      },
    ]);
    setTimeline((current) => [
      ...current,
      {
        turn: current.length + 1,
        label: nextVisual.label,
        confidence: nextVisual.confidence,
        mismatch: false,
      },
    ]);
  }

  function completeVisualCapture(imageUrl, imageData) {
    const nextVisual = analyzePixels(imageData, demoEmotion);
    completeVisualCaptureFromResult(imageUrl, nextVisual, OPENING_QUESTIONS[nextVisual.label]);
  }

  async function captureFrame() {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });

    if (!video || !video.videoWidth) {
      captureDemoFrame();
      return;
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const imageUrl = canvas.toDataURL("image/png");

    try {
      setCameraError("");
      setApiNotice("Using real Python visual model...");
      const blob = await canvasToBlob(canvas);
      const payload = await analyzeVisual(blob);

      if (payload.warning) {
        setCameraError(payload.warning);
        setApiNotice("Real visual model did not detect a face.");
        return;
      }

      const nextVisual = apiVisualToState(payload.visual);
      const opening = payload.opening_question?.question || OPENING_QUESTIONS[nextVisual.label];
      setApiMode("real");
      setApiNotice("Connected to real Python models.");
      completeVisualCaptureFromResult(imageUrl, nextVisual, opening);
    } catch (error) {
      const nextVisual = analyzePixels(imageData, demoEmotion);
      setApiMode("demo");
      setApiNotice(`Python API unavailable, using browser demo fallback. ${error.message}`);
      completeVisualCaptureFromResult(imageUrl, nextVisual, OPENING_QUESTIONS[nextVisual.label]);
    }
  }

  function captureDemoFrame() {
    const imageUrl = capturePlaceholder();
    const image = new Image();
    image.onload = () => {
      const canvas = canvasRef.current;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      canvas.width = image.width;
      canvas.height = image.height;
      ctx.drawImage(image, 0, 0);
      completeVisualCapture(imageUrl, ctx.getImageData(0, 0, canvas.width, canvas.height));
    };
    image.src = imageUrl;
  }

  async function processReply(replyText) {
    const trimmed = replyText.trim();
    if (!trimmed || !visualResult) return;

    let nextText;
    let nextFusion;
    let reply;

    if (visualResult.apiPayload) {
      try {
        setApiNotice("Using real Python text, fusion, and question models...");
        const payload = await respondWithModels({
          text: trimmed,
          visualResult,
          history,
          fusionStrategy,
          visualWeight,
        });

        nextText = apiTextToState(payload.text);
        nextFusion = {
          ...apiFusionToState(payload.fusion),
          strategyUsed: payload.question?.strategy_used || "real_python_engine",
        };
        reply = payload.question?.question || questionForFusion(nextFusion, history.length + 1);
        setApiMode("real");
        setApiNotice("Connected to real Python models.");
      } catch (error) {
        setApiMode("demo");
        setApiNotice(`Python API unavailable, using browser demo fallback. ${error.message}`);
      }
    }

    if (!nextText || !nextFusion || !reply) {
      nextText = analyzeText(trimmed);
      nextFusion = fuseResults(visualResult, nextText, visualWeight, fusionStrategy);
      reply = questionForFusion(nextFusion, history.length + 1);
    }

    setTextResult(nextText);
    setFusionResult(nextFusion);
    setHistory((current) => [
      ...current,
      { role: "user", content: trimmed },
      {
        role: "assistant",
        content: reply,
        isOpening: false,
        emotionState: { label: nextFusion.label, mismatch: nextFusion.mismatchDetected },
      },
    ]);
    setTimeline((current) => [
      ...current,
      {
        turn: current.length + 1,
        label: nextFusion.label,
        confidence: nextFusion.confidence,
        mismatch: nextFusion.mismatchDetected,
      },
    ]);
    setMessage("");
  }

  function submitMessage(event) {
    event.preventDefault();
    processReply(message);
  }

  async function analyzeUploadedAudio() {
    if (!audioFile) return;
    setAudioBusy(true);
    try {
      const payload = await analyzeAudioEmotion(audioFile);
      setAudioResult(payload);
    } catch (error) {
      setAudioResult(fallbackMediaResult(audioFile, "audio", error.message));
    } finally {
      setAudioBusy(false);
    }
  }

  async function analyzeUploadedVideo() {
    if (!videoFile) return;
    setVideoBusy(true);
    try {
      const payload = await analyzeVideoEmotion(videoFile);
      setVideoResult(payload);
    } catch (error) {
      setVideoResult(fallbackMediaResult(videoFile, "video", error.message));
    } finally {
      setVideoBusy(false);
    }
  }

  function resetSession() {
    setVisualResult(null);
    setCapturedImage("");
    setTextResult(null);
    setFusionResult(null);
    setMessage("");
    setHistory([]);
    setTimeline([]);
    setApiNotice("");
    setAudioFile(null);
    setAudioResult(null);
    setVideoFile(null);
    setVideoResult(null);
  }

  const currentStatus = fusionResult?.mismatchDetected ? "Mismatch" : visualResult ? "Aligned" : "Waiting";
  const activeScores = fusionResult?.scores || visualResult?.scores || blankScores(0);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <Brain size={32} />
          <div>
            <h1>MoodSyncAI</h1>
            <p>Emotion-aware chat buddy</p>
          </div>
        </div>

        <div className="sidebar-section">
          <h2>Model Status</h2>
          <StatusPill ok={apiMode === "real"} label="API Mode" value={apiMode === "real" ? "real" : "demo"} />
          <StatusPill ok label="Visual CNN" value={apiMode === "real" ? "Python" : "demo"} />
          <StatusPill ok label="Text BERT" value={apiMode === "real" ? "Python" : "demo"} />
          <StatusPill ok label="Fusion" value={fusionStrategy} />
          <StatusPill ok={apiMode === "real"} label="Ollama" value={apiMode === "real" ? "API" : "fallback"} />
          <StatusPill ok={audioResult?.mode !== "demo"} label="Audio HF" value={audioResult?.mode || "ready"} />
          <StatusPill ok={videoResult?.mode !== "demo"} label="Video HF" value={videoResult?.mode || "ready"} />
          {apiNotice ? <p className="api-notice">{apiNotice}</p> : null}
        </div>

        <div className="sidebar-section">
          <h2>Fusion Settings</h2>
          <div className="segmented" role="group" aria-label="Fusion strategy">
            <button className={fusionStrategy === "simple" ? "active" : ""} onClick={() => setFusionStrategy("simple")}>
              Simple
            </button>
            <button className={fusionStrategy === "learned" ? "active" : ""} onClick={() => setFusionStrategy("learned")}>
              Learned
            </button>
          </div>
          <label className="slider-label" htmlFor="visual-weight">
            <span>Visual weight</span>
            <strong>{visualWeight.toFixed(2)}</strong>
          </label>
          <input
            id="visual-weight"
            type="range"
            min="0"
            max="1"
            step="0.05"
            value={visualWeight}
            onChange={(event) => setVisualWeight(Number(event.target.value))}
          />
          <div className="weight-row">
            <span>Visual {percent(visualWeight)}</span>
            <span>Text {percent(textWeight)}</span>
          </div>
        </div>

        <div className="sidebar-section">
          <h2>Emotion Timeline</h2>
          <TimelineChart data={timeline} />
          <div className="timeline-legend">
            <span>{timeline.length} turns</span>
            <span>{currentStatus}</span>
          </div>
        </div>

        <button className="secondary full-width" onClick={resetSession}>
          <RefreshCw size={16} />
          Reset Session
        </button>
      </aside>

      <main className="main">
        <header className="topbar">
          <div>
            <span className="eyebrow">DA3 Deep Learning & GenAI Final Project</span>
            <h2>Multimodal emotion-aware conversation lab</h2>
          </div>
          <div className={fusionResult?.mismatchDetected ? "state-badge warning" : "state-badge"}>
            {fusionResult?.mismatchDetected ? <CircleAlert size={18} /> : <CheckCircle2 size={18} />}
            {currentStatus}
          </div>
        </header>

        <section className="workspace">
          <div className="panel visual-panel">
            <div className="panel-heading">
              <div>
                <span>Module 1</span>
                <h3>Visual Emotion CNN</h3>
              </div>
              <Camera size={20} />
            </div>

            <div className="camera-frame">
              {cameraActive ? (
                <video ref={videoRef} autoPlay playsInline muted />
              ) : capturedImage ? (
                <img src={capturedImage} alt="Captured visual sample" />
              ) : (
                <div className="camera-empty">
                  <VideoOff size={34} />
                </div>
              )}
            </div>

            {cameraError ? <p className="inline-alert">{cameraError}</p> : null}

            <div className="control-row">
              <button className="primary" onClick={cameraActive ? captureFrame : startCamera}>
                {cameraActive ? <Camera size={17} /> : <Video size={17} />}
                {cameraActive ? "Capture" : "Start Camera"}
              </button>
              <button className="secondary" onClick={cameraActive ? stopCamera : captureDemoFrame}>
                {cameraActive ? <VideoOff size={17} /> : <Sparkles size={17} />}
                {cameraActive ? "Stop" : "Demo Capture"}
              </button>
            </div>

            <label className="select-label" htmlFor="demo-emotion">Demo signal</label>
            <select id="demo-emotion" value={demoEmotion} onChange={(event) => setDemoEmotion(event.target.value)}>
              <option value="auto">Auto from frame</option>
              {EMOTIONS.map((emotion) => (
                <option value={emotion} key={emotion}>
                  {VISUAL_LABELS[emotion]}
                </option>
              ))}
            </select>

            <div className="result-callout">
              <span>Detected</span>
              <strong>{visualResult ? VISUAL_LABELS[visualResult.label] : "No capture"}</strong>
              <small>{visualResult ? percent(visualResult.confidence) : "0%"}</small>
            </div>

            <EmotionBars scores={visualResult?.scores || blankScores(0)} compact />
          </div>

          <div className="panel fusion-panel">
            <div className="panel-heading">
              <div>
                <span>Modules 2 & 3</span>
                <h3>Text + Fusion Dashboard</h3>
              </div>
              <BarChart3 size={20} />
            </div>

            <div className="modality-grid">
              <ModalityTile title="Visual" label={visualResult?.label || "waiting"} confidence={visualResult?.confidence || 0} />
              <ModalityTile title="Text" label={textResult?.label || "waiting"} confidence={textResult?.confidence || 0} />
              <ModalityTile title="Fused" label={fusionResult?.label || visualResult?.label || "waiting"} confidence={fusionResult?.confidence || visualResult?.confidence || 0} />
            </div>

            <div className={fusionResult?.mismatchDetected ? "fusion-status mismatch" : "fusion-status"}>
              <div>
                <span>{fusionResult?.mismatchDetected ? "Mismatch detected" : "Congruence"}</span>
                <strong>{fusionResult ? percent(fusionResult.congruence) : visualResult ? "100%" : "0%"}</strong>
              </div>
              <Activity size={24} />
            </div>

            <div className="metric-strip">
              <div>
                <span>Sentiment</span>
                <strong>{textResult?.sentimentLabel || "pending"}</strong>
              </div>
              <div>
                <span>Mismatch conf.</span>
                <strong>{percent(fusionResult?.mismatchConfidence || 0)}</strong>
              </div>
              <div>
                <span>Strategy</span>
                <strong>{fusionResult?.strategyUsed?.replaceAll("_", " ") || "opening question"}</strong>
              </div>
            </div>

            <div className="chart-block">
              <div className="chart-title">
                <span>Fused distribution</span>
                <b>{fusionResult?.label || visualResult?.label || "waiting"}</b>
              </div>
              <EmotionBars scores={activeScores} />
            </div>

            <div className="context-box">
              {fusionResult?.contextSummary || "Capture a visual signal, then reply in chat to activate multimodal fusion."}
            </div>
          </div>

          <div className="panel chat-panel">
            <div className="panel-heading">
              <div>
                <span>Modules 4 & 5</span>
                <h3>Adaptive Chat</h3>
              </div>
              <MessageCircle size={20} />
            </div>

            <div className="chat-log">
              {history.length === 0 ? (
                <div className="chat-empty">Capture a face to start.</div>
              ) : (
                history.map((turn, index) => (
                  <div className={`chat-turn ${turn.role}`} key={`${turn.role}-${index}`}>
                    <div className={turn.isOpening ? "bubble opening" : "bubble"}>
                      <span>{turn.role === "assistant" ? (turn.isOpening ? "MoodSync opening" : "MoodSync") : "You"}</span>
                      <p>{turn.content}</p>
                      {turn.emotionState ? (
                        <small className={turn.emotionState.mismatch ? "turn-state warning" : "turn-state"}>
                          {turn.emotionState.label} · {turn.emotionState.mismatch ? "mismatch" : "aligned"}
                        </small>
                      ) : null}
                    </div>
                  </div>
                ))
              )}
            </div>

            <form className="composer" onSubmit={submitMessage}>
              <input
                value={message}
                onChange={(event) => setMessage(event.target.value)}
                placeholder={visualResult ? "Type your reply..." : "Capture first..."}
                disabled={!visualResult}
              />
              <button className="primary icon-only" disabled={!visualResult || !message.trim()} aria-label="Send message">
                <Send size={18} />
              </button>
            </form>

            <div className="quick-replies" aria-label="Quick replies">
              {QUICK_REPLIES.map((reply) => (
                <button key={reply} className="reply-chip" disabled={!visualResult} onClick={() => processReply(reply)}>
                  {reply}
                </button>
              ))}
            </div>
          </div>
        </section>

        <section className="media-lab" aria-label="Independent uploaded media emotion modules">
          <UploadEmotionModule
            title="Audio Emotion Recognition"
            subtitle="Module 6"
            icon={<FileAudio size={20} />}
            accept="audio/*"
            file={audioFile}
            result={audioResult}
            busy={audioBusy}
            onFileChange={(event) => {
              setAudioFile(event.target.files?.[0] || null);
              setAudioResult(null);
            }}
            onAnalyze={analyzeUploadedAudio}
          />

          <UploadEmotionModule
            title="Video Emotion Recognition"
            subtitle="Module 7"
            icon={<Film size={20} />}
            accept="video/*"
            file={videoFile}
            result={videoResult}
            busy={videoBusy}
            onFileChange={(event) => {
              setVideoFile(event.target.files?.[0] || null);
              setVideoResult(null);
            }}
            onAnalyze={analyzeUploadedVideo}
          />
        </section>
      </main>

      <canvas ref={canvasRef} className="hidden-canvas" />
    </div>
  );
}
