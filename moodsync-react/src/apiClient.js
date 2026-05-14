/**
 * Base URL for MoodSync FastAPI.
 * - Default (unset): same-origin `/api/...` so Vite's dev/preview proxy can reach Python on 127.0.0.1:8000
 *   (fixes CORS when the app runs on :5174+ or http://<LAN-IP>:5173, and avoids "wrong localhost" on phones).
 * - Set VITE_API_BASE_URL when the UI and API are on different deployed origins.
 */
function resolveApiBase() {
  const raw = import.meta.env.VITE_API_BASE_URL;
  if (typeof raw === "string" && raw.trim() !== "") {
    return raw.trim().replace(/\/$/, "");
  }
  return "";
}

const API_BASE_URL = resolveApiBase();

function apiUrl(path) {
  const p = path.startsWith("/") ? path : `/${path}`;
  return API_BASE_URL ? `${API_BASE_URL}${p}` : p;
}

const VISUAL_TO_SHARED = {
  Angry: "anger",
  Disgusted: "disgust",
  Fearful: "fear",
  Happy: "joy",
  Neutral: "neutral",
  Sad: "sadness",
  Surprised: "surprise",
  none: "neutral",
};

function normalizeVisualScores(visual) {
  if (visual.aligned_scores) return visual.aligned_scores;

  return Object.fromEntries(
    Object.entries(visual.scores || {}).map(([label, score]) => [VISUAL_TO_SHARED[label] || label, score])
  );
}

export function apiVisualToState(visual) {
  const label = VISUAL_TO_SHARED[visual.emotion_label] || visual.emotion_label || "neutral";
  return {
    label,
    confidence: visual.confidence || 0,
    scores: normalizeVisualScores(visual),
    faceDetected: Boolean(visual.face_detected),
    faceBox: visual.face_box,
    apiPayload: {
      emotion_label: visual.emotion_label,
      confidence: visual.confidence || 0,
      scores: visual.scores || {},
      face_box: visual.face_box,
      face_detected: Boolean(visual.face_detected),
    },
  };
}

export function apiTextToState(text) {
  return {
    label: text.emotion?.label || "neutral",
    confidence: text.emotion?.confidence || 0,
    emotionScores: text.emotion?.scores || {},
    sentimentLabel: text.sentiment?.label || "NEUTRAL",
    sentimentConfidence: text.sentiment?.confidence || 0,
    sentimentScores: text.sentiment?.scores || {},
  };
}

export function apiFusionToState(fusion) {
  return {
    label: fusion.fused_emotion?.label || "neutral",
    confidence: fusion.fused_emotion?.confidence || 0,
    scores: fusion.fused_emotion?.scores || {},
    mismatchDetected: Boolean(fusion.mismatch?.detected),
    mismatchConfidence: fusion.mismatch?.confidence || 0,
    congruence: fusion.congruence_score || 0,
    visualDominant: fusion.modalities?.visual?.dominant || "neutral",
    textDominant: fusion.modalities?.text?.dominant || "neutral",
    textSentiment: fusion.modalities?.text?.sentiment || "NEUTRAL",
    strategyUsed: "real_python_engine",
    contextSummary: fusion.context_summary || "",
  };
}

export function historyToApi(history) {
  return history.map((turn) => ({
    role: turn.role,
    content: turn.content,
    timestamp: turn.timestamp || new Date().toISOString(),
    emotion_state: turn.emotionState || null,
  }));
}

export async function analyzeVisual(imageBlob) {
  const form = new FormData();
  form.append("image", imageBlob, "camera-frame.png");

  const response = await fetch(apiUrl("/api/visual"), {
    method: "POST",
    body: form,
  });

  if (!response.ok) {
    const detail = await readError(response);
    throw new Error(detail || `Visual API failed (${response.status})`);
  }

  return response.json();
}

export async function respondWithModels({ text, visualResult, history, fusionStrategy, visualWeight }) {
  const response = await fetch(apiUrl("/api/respond"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      visual_result: visualResult.apiPayload,
      conversation_history: historyToApi(history),
      fusion_strategy: fusionStrategy,
      visual_weight: visualWeight,
    }),
  });

  if (!response.ok) {
    const detail = await readError(response);
    throw new Error(detail || `Response API failed (${response.status})`);
  }

  return response.json();
}

export async function analyzeAudioEmotion(file) {
  return analyzeMediaEmotion("/api/audio-emotion", file, "audio");
}

export async function analyzeVideoEmotion(file) {
  return analyzeMediaEmotion("/api/video-emotion", file, "video");
}

async function analyzeMediaEmotion(path, file, fieldName) {
  const form = new FormData();
  form.append("file", file, file.name || `${fieldName}-upload`);

  const response = await fetch(apiUrl(path), {
    method: "POST",
    body: form,
  });

  if (!response.ok) {
    const detail = await readError(response);
    throw new Error(detail || `${fieldName} emotion API failed (${response.status})`);
  }

  return response.json();
}

async function readError(response) {
  try {
    const payload = await response.json();
    return typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail);
  } catch {
    return response.text();
  }
}
