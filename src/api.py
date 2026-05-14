"""
MoodSyncAI FastAPI Backend
==========================
Connects the React frontend to the real Python emotion models:

  - VisualEmotionCNN with model.weights.h5
  - TextAnalysisPipeline with HuggingFace emotion/sentiment models
  - FusionLayer for multimodal fusion
  - GenerativeQuestionEngine with Ollama fallback support

Run from the project root:
  uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

SRC_DIR = Path(__file__).resolve().parent
REPO_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


VISUAL_TO_TEXT_LABEL = {
    "Angry": "anger",
    "Disgusted": "disgust",
    "Fearful": "fear",
    "Happy": "joy",
    "Neutral": "neutral",
    "Sad": "sadness",
    "Surprised": "surprise",
    "none": "neutral",
}


app = FastAPI(title="MoodSyncAI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    # Vite may pick another port; direct fetch to :8000 (without proxy) needs
    # a matching Origin.
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatTurnPayload(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str
    timestamp: str = ""
    emotion_state: Optional[Dict[str, Any]] = None


class VisualPayload(BaseModel):
    emotion_label: str
    confidence: float
    scores: Dict[str, float]
    face_box: Optional[List[int]] = None
    face_detected: bool = True


class RespondRequest(BaseModel):
    text: str = Field(..., min_length=1)
    visual_result: VisualPayload
    conversation_history: List[ChatTurnPayload] = Field(default_factory=list)
    fusion_strategy: Literal["simple", "learned"] = "simple"
    visual_weight: float = Field(default=0.55, ge=0.0, le=1.0)


def _model_status(name: str, loader) -> Dict[str, Any]:
    try:
        loader()
        return {"name": name, "available": True, "error": None}
    except Exception as exc:
        return {"name": name, "available": False, "error": str(exc)}


@lru_cache(maxsize=1)
def get_visual_model():
    from visual_emotion_cnn import VisualEmotionCNN

    return VisualEmotionCNN(
        weights_path=SRC_DIR / "model.weights.h5",
        cascade_path=SRC_DIR / "haarcascade_frontalface_default.xml",
    )


@lru_cache(maxsize=1)
def get_text_pipeline():
    from text_analysis_pipeline import TextAnalysisPipeline

    device = os.getenv("MOODSYNC_TEXT_DEVICE", "cpu")
    return TextAnalysisPipeline(device=device, use_pipeline_api=True)


@lru_cache(maxsize=4)
def get_fusion_layer(strategy: str, visual_weight: float):
    from fusion_layer import FusionLayer

    if strategy == "simple":
        return FusionLayer(
            strategy="simple",
            visual_weight=visual_weight,
            text_weight=1.0 - visual_weight,
        )
    return FusionLayer(strategy="learned", device="cpu")


@lru_cache(maxsize=1)
def get_question_engine():
    from generative_question_engine import GenerativeQuestionEngine

    return GenerativeQuestionEngine(
        model=os.getenv("MOODSYNC_OLLAMA_MODEL", "llama3.1:8b"),
        max_tokens=60,
        temperature=0.65,
    )


@lru_cache(maxsize=1)
def get_audio_emotion_service():
    from media_emotion_service import AudioEmotionService

    return AudioEmotionService(model_id=os.getenv("MOODSYNC_AUDIO_MODEL", "superb/wav2vec2-base-superb-er"))


@lru_cache(maxsize=1)
def get_video_emotion_service():
    from media_emotion_service import VideoEmotionService

    return VideoEmotionService(model_id=os.getenv("MOODSYNC_VIDEO_MODEL", "trpakov/vit-face-expression"))


def decode_upload_to_frame(upload: UploadFile, data: bytes) -> np.ndarray:
    import cv2

    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode image '{upload.filename or 'camera frame'}'.",
        )
    return frame


def visual_to_dict(result) -> Dict[str, Any]:
    payload = result.to_dict()
    payload["aligned_scores"] = {
        VISUAL_TO_TEXT_LABEL.get(label, label): float(score)
        for label, score in result.scores.items()
    }
    return payload


def visual_from_payload(payload: VisualPayload):
    from visual_emotion_cnn import VisualAnalysisResult

    face_box = tuple(payload.face_box) if payload.face_box else None
    return VisualAnalysisResult(
        emotion_label=payload.emotion_label,
        confidence=float(payload.confidence),
        scores={k: float(v) for k, v in payload.scores.items()},
        face_box=face_box,
        face_detected=bool(payload.face_detected),
    )


def history_from_payload(turns: List[ChatTurnPayload]) -> List[ChatTurn]:
    from generative_question_engine import ChatTurn

    return [
        ChatTurn(
            timestamp=turn.timestamp,
            role=turn.role,
            content=turn.content,
            emotion_state=turn.emotion_state,
        )
        for turn in turns
    ]


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "models": {
            "visual": {
                "weights": str(SRC_DIR / "model.weights.h5"),
                "weights_exists": (SRC_DIR / "model.weights.h5").exists(),
                "loaded": get_visual_model.cache_info().currsize > 0,
            },
            "text": {"loaded": get_text_pipeline.cache_info().currsize > 0},
            "question_engine": {"loaded": get_question_engine.cache_info().currsize > 0},
            "audio_upload": {"loaded": get_audio_emotion_service.cache_info().currsize > 0},
            "video_upload": {"loaded": get_video_emotion_service.cache_info().currsize > 0},
        },
    }


@app.get("/api/status")
def status(load: bool = False) -> Dict[str, Any]:
    if not load:
        return health()

    return {
        "ok": True,
        "models": {
            "visual": _model_status("VisualEmotionCNN", get_visual_model),
            "text": _model_status("TextAnalysisPipeline", get_text_pipeline),
            "question_engine": _model_status("GenerativeQuestionEngine", get_question_engine),
            "audio_upload": _model_status("AudioEmotionService", get_audio_emotion_service),
            "video_upload": _model_status("VideoEmotionService", get_video_emotion_service),
        },
    }


@app.post("/api/visual")
async def analyze_visual(image: UploadFile = File(...)) -> Dict[str, Any]:
    frame = decode_upload_to_frame(image, await image.read())
    visual_result = get_visual_model().predict_frame(frame)

    if not visual_result.face_detected:
        return {
            "visual": visual_to_dict(visual_result),
            "opening_question": None,
            "warning": "No face detected. Please position your face clearly and try again.",
        }

    opening = get_question_engine().generate_opening_question(visual_result)
    return {
        "visual": visual_to_dict(visual_result),
        "opening_question": opening.__dict__,
        "warning": None,
    }


@app.post("/api/respond")
def respond(request: RespondRequest) -> Dict[str, Any]:
    visual_result = visual_from_payload(request.visual_result)

    try:
        text_result = get_text_pipeline().analyze(request.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Text analysis failed: {exc}") from exc

    try:
        fusion = get_fusion_layer(
            request.fusion_strategy,
            round(float(request.visual_weight), 2),
        ).fuse(visual_result, text_result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Fusion failed: {exc}") from exc

    question = get_question_engine().generate_question(
        fused_result=fusion,
        conversation_history=history_from_payload(request.conversation_history),
        user_text=request.text,
    )

    return {
        "text": text_result.to_dict(),
        "fusion": fusion.to_dict(),
        "question": question.__dict__,
    }


@app.post("/api/audio-emotion")
async def analyze_audio_emotion(file: UploadFile = File(...)) -> Dict[str, Any]:
    return get_audio_emotion_service().analyze(
        data=await file.read(),
        filename=file.filename or "uploaded-audio",
    )


@app.post("/api/video-emotion")
async def analyze_video_emotion(file: UploadFile = File(...)) -> Dict[str, Any]:
    return get_video_emotion_service().analyze(
        data=await file.read(),
        filename=file.filename or "uploaded-video",
    )
