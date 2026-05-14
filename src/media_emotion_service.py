"""
Independent Hugging Face media emotion analyzers for MoodSyncAI.

These services support upload-only audio and video modules. They are separate
from the live webcam CNN, text BERT, fusion layer, and adaptive chat flow.
"""

from __future__ import annotations

import math
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np


EMOTIONS = ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise")

AUDIO_MODEL_ID = "superb/wav2vec2-base-superb-er"
VIDEO_MODEL_ID = "trpakov/vit-face-expression"

LABEL_MAP = {
    "ang": "anger",
    "anger": "anger",
    "angry": "anger",
    "dis": "disgust",
    "disgust": "disgust",
    "disgusted": "disgust",
    "fea": "fear",
    "fear": "fear",
    "fearful": "fear",
    "hap": "joy",
    "happy": "joy",
    "happiness": "joy",
    "joy": "joy",
    "neu": "neutral",
    "neutral": "neutral",
    "sad": "sadness",
    "sadness": "sadness",
    "sur": "surprise",
    "surprise": "surprise",
    "surprised": "surprise",
}


def _blank_scores(value: float = 0.0) -> Dict[str, float]:
    return {emotion: float(value) for emotion in EMOTIONS}


def _normalize(scores: Dict[str, float]) -> Dict[str, float]:
    total = sum(max(float(scores.get(emotion, 0.0)), 0.0) for emotion in EMOTIONS)
    if total <= 0:
        return _blank_scores(1.0 / len(EMOTIONS))
    return {emotion: max(float(scores.get(emotion, 0.0)), 0.0) / total for emotion in EMOTIONS}


def _dominant(scores: Dict[str, float]) -> str:
    return max(EMOTIONS, key=lambda emotion: scores.get(emotion, 0.0))


def _canonical_label(label: str) -> str:
    clean = str(label).strip().lower().replace("label_", "")
    return LABEL_MAP.get(clean, LABEL_MAP.get(clean[:3], "neutral"))


def _scores_from_pipeline(items: Iterable[Dict[str, Any]]) -> Dict[str, float]:
    scores = _blank_scores()
    for item in items:
        label = _canonical_label(item.get("label", "neutral"))
        scores[label] += float(item.get("score", 0.0))
    return _normalize(scores)


def _result(
    *,
    modality: str,
    filename: str,
    model: str,
    mode: str,
    scores: Dict[str, float],
    warning: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    normalized = _normalize(scores)
    label = _dominant(normalized)
    return {
        "modality": modality,
        "filename": filename,
        "model": model,
        "mode": mode,
        "emotionLabel": label,
        "confidence": normalized[label],
        "scores": normalized,
        "warning": warning,
        "metadata": metadata or {},
    }


def _demo_scores_from_name(filename: str) -> Dict[str, float]:
    lower = filename.lower()
    hints = {
        "happy": "joy",
        "joy": "joy",
        "smile": "joy",
        "sad": "sadness",
        "cry": "sadness",
        "angry": "anger",
        "mad": "anger",
        "fear": "fear",
        "scared": "fear",
        "surprise": "surprise",
        "neutral": "neutral",
    }
    label = "neutral"
    for needle, emotion in hints.items():
        if needle in lower:
            label = emotion
            break

    scores = _blank_scores(0.05)
    scores[label] = 0.7 if label != "neutral" else 0.62
    return _normalize(scores)


class AudioEmotionService:
    def __init__(self, model_id: str = AUDIO_MODEL_ID):
        self.model_id = model_id
        self._pipe = None

    def _pipeline(self):
        if self._pipe is None:
            from transformers import pipeline

            self._pipe = pipeline("audio-classification", model=self.model_id)
        return self._pipe

    def analyze(self, data: bytes, filename: str) -> Dict[str, Any]:
        if not data:
            return _result(
                modality="audio",
                filename=filename,
                model=self.model_id,
                mode="demo",
                scores=_demo_scores_from_name(filename),
                warning="Uploaded audio was empty; demo scores were returned.",
            )

        suffix = Path(filename or "audio.wav").suffix or ".wav"
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as handle:
                handle.write(data)
                handle.flush()
                predictions = self._pipeline()(handle.name, top_k=None)
        except Exception as exc:
            return _result(
                modality="audio",
                filename=filename,
                model=self.model_id,
                mode="demo",
                scores=_demo_scores_from_name(filename),
                warning=f"Audio Hugging Face model unavailable: {exc}",
            )

        return _result(
            modality="audio",
            filename=filename,
            model=self.model_id,
            mode="real",
            scores=_scores_from_pipeline(predictions),
            metadata={"rawLabels": predictions},
        )


class VideoEmotionService:
    def __init__(self, model_id: str = VIDEO_MODEL_ID, max_frames: int = 8):
        self.model_id = model_id
        self.max_frames = max_frames
        self._pipe = None

    def _pipeline(self):
        if self._pipe is None:
            from transformers import pipeline

            self._pipe = pipeline("image-classification", model=self.model_id)
        return self._pipe

    def analyze(self, data: bytes, filename: str) -> Dict[str, Any]:
        if not data:
            return _result(
                modality="video",
                filename=filename,
                model=self.model_id,
                mode="demo",
                scores=_demo_scores_from_name(filename),
                warning="Uploaded video was empty; demo scores were returned.",
            )

        suffix = Path(filename or "video.mp4").suffix or ".mp4"
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as handle:
                handle.write(data)
                handle.flush()
                frames = self._sample_video_frames(Path(handle.name))

            if not frames:
                raise ValueError("No readable frames found in uploaded video.")

            raw_scores: List[Dict[str, float]] = []
            frame_labels: List[str] = []
            for frame in frames:
                predictions = self._pipeline()(frame, top_k=None)
                scores = _scores_from_pipeline(predictions)
                raw_scores.append(scores)
                frame_labels.append(_dominant(scores))
        except Exception as exc:
            return _result(
                modality="video",
                filename=filename,
                model=self.model_id,
                mode="demo",
                scores=_demo_scores_from_name(filename),
                warning=f"Video Hugging Face model unavailable: {exc}",
            )

        averaged = _blank_scores()
        for scores in raw_scores:
            for emotion in EMOTIONS:
                averaged[emotion] += scores[emotion] / len(raw_scores)

        return _result(
            modality="video",
            filename=filename,
            model=self.model_id,
            mode="real",
            scores=averaged,
            metadata={
                "framesAnalyzed": len(raw_scores),
                "frameEmotionCounts": dict(Counter(frame_labels)),
            },
        )

    def _sample_video_frames(self, path: Path):
        import cv2
        from PIL import Image

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            return []

        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames > 0:
            indices = np.linspace(0, max(total_frames - 1, 0), self.max_frames, dtype=int)
        else:
            indices = np.arange(self.max_frames)

        frames = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            frame = self._crop_largest_face(frame)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))

        capture.release()
        return frames

    def _crop_largest_face(self, frame: np.ndarray) -> np.ndarray:
        import cv2

        cascade_path = Path(__file__).resolve().parent / "haarcascade_frontalface_default.xml"
        if not cascade_path.exists():
            return frame

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detector = cv2.CascadeClassifier(str(cascade_path))
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
        if len(faces) == 0:
            return frame

        x, y, w, h = max(faces, key=lambda box: int(box[2]) * int(box[3]))
        pad = int(math.floor(max(w, h) * 0.18))
        x1 = max(int(x) - pad, 0)
        y1 = max(int(y) - pad, 0)
        x2 = min(int(x + w) + pad, frame.shape[1])
        y2 = min(int(y + h) + pad, frame.shape[0])
        return frame[y1:y2, x1:x2]
