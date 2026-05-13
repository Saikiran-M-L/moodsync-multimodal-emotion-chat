"""
MoodSyncAI - Text Analysis Pipeline
=====================================
Unified text emotion + sentiment analysis module for the multimodal chat buddy.

Models:
  - Emotion: j-hartmann/emotion-english-distilroberta-base (7 classes)
  - Sentiment: distilbert-base-uncased-finetuned-sst-2-english (2 classes)

Author: MoodSyncAI Project
"""

from pathlib import Path

import torch
import numpy as np
from typing import Dict, List, Union, Optional
from dataclasses import dataclass
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline as hf_pipeline,
    Pipeline,
)

SRC_DIR = Path(__file__).resolve().parent


@dataclass
class TextAnalysisResult:
    """Structured output for a single text analysis."""

    # Original input
    text: str

    # Emotion predictions (7 classes)
    emotion_label: str
    emotion_confidence: float
    emotion_scores: Dict[str, float]

    # Sentiment predictions (2 classes)
    sentiment_label: str
    sentiment_confidence: float
    sentiment_scores: Dict[str, float]

    # Derived fusion-ready features
    is_negative_emotion: bool
    is_positive_sentiment: bool

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "text": self.text,
            "emotion": {
                "label": self.emotion_label,
                "confidence": round(self.emotion_confidence, 4),
                "scores": {k: round(v, 4) for k, v in self.emotion_scores.items()}
            },
            "sentiment": {
                "label": self.sentiment_label,
                "confidence": round(self.sentiment_confidence, 4),
                "scores": {k: round(v, 4) for k, v in self.sentiment_scores.items()}
            },
            "features": {
                "is_negative_emotion": self.is_negative_emotion,
                "is_positive_sentiment": self.is_positive_sentiment
            }
        }

    def __repr__(self) -> str:
        return (f"TextAnalysisResult(\n"
                f"  text='{self.text[:50]}{'...' if len(self.text) > 50 else ''}',\n"
                f"  emotion={self.emotion_label} ({self.emotion_confidence:.2%}),\n"
                f"  sentiment={self.sentiment_label} ({self.sentiment_confidence:.2%})\n)")


class TextAnalysisPipeline:
    """
    Unified pipeline for text emotion and sentiment analysis.

    Loads two transformer models and provides a single analyze() interface.
    Uses lazy initialization and caches models in memory.

    Usage:
        >>> ta = TextAnalysisPipeline(device="cpu")
        >>> result = ta.analyze("I'm fine, everything is great.")
        >>> print(result.emotion_label, result.sentiment_label)
    """

    EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
    SENTIMENT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

    EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
    NEGATIVE_EMOTIONS = {"anger", "disgust", "fear", "sadness"}

    SENTIMENT_LABELS = ["NEGATIVE", "POSITIVE"]

    def __init__(
        self,
        device: Optional[str] = None,
        use_pipeline_api: bool = True,
        batch_size: int = 1
    ):
        """
        Initialize the text analysis pipeline.

        Args:
            device: 'cuda', 'cpu', or None (auto-detect)
            use_pipeline_api: If True, uses HuggingFace pipeline (simpler, slightly slower).
                             If False, uses direct model inference (faster, more control).
            batch_size: Batch size for pipeline API
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_pipeline_api = use_pipeline_api
        self.batch_size = batch_size

        # Lazy-loaded components
        self._emotion_pipe: Optional[Pipeline] = None
        self._sentiment_pipe: Optional[Pipeline] = None

        self._emotion_tokenizer = None
        self._emotion_model = None
        self._sentiment_tokenizer = None
        self._sentiment_model = None

        print(
            f"[TextAnalysisPipeline] Initialized "
            f"(device={self.device}, api={'pipeline' if use_pipeline_api else 'direct'}, "
            f"src_dir={SRC_DIR})"
        )

    def _load_emotion(self):
        """Lazy-load emotion model."""
        if self._emotion_pipe is not None or self._emotion_model is not None:
            return

        print(f"[TextAnalysisPipeline] Loading emotion model: {self.EMOTION_MODEL}")

        if self.use_pipeline_api:
            self._emotion_pipe = hf_pipeline(
                "text-classification",
                model=self.EMOTION_MODEL,
                return_all_scores=True,
                device=0 if self.device == "cuda" else -1,
                batch_size=self.batch_size
            )
        else:
            self._emotion_tokenizer = AutoTokenizer.from_pretrained(self.EMOTION_MODEL)
            self._emotion_model = AutoModelForSequenceClassification.from_pretrained(self.EMOTION_MODEL)
            self._emotion_model.to(self.device)
            self._emotion_model.eval()

    def _load_sentiment(self):
        """Lazy-load sentiment model."""
        if self._sentiment_pipe is not None or self._sentiment_model is not None:
            return

        print(f"[TextAnalysisPipeline] Loading sentiment model: {self.SENTIMENT_MODEL}")

        if self.use_pipeline_api:
            self._sentiment_pipe = hf_pipeline(
                "text-classification",
                model=self.SENTIMENT_MODEL,
                return_all_scores=True,
                device=0 if self.device == "cuda" else -1,
                batch_size=self.batch_size
            )
        else:
            self._sentiment_tokenizer = AutoTokenizer.from_pretrained(self.SENTIMENT_MODEL)
            self._sentiment_model = AutoModelForSequenceClassification.from_pretrained(self.SENTIMENT_MODEL)
            self._sentiment_model.to(self.device)
            self._sentiment_model.eval()

    @staticmethod
    def _normalize_hf_classification_scores(raw) -> List[dict]:
        """
        HF text-classification output shape varies by version:
        - One sequence, all scores: [{"label": ..., "score": ...}, ...]
        - Batched: [[{...}, ...], ...]
        Taking raw[0] on the first form yields a single dict; iterating it walks string keys
        and raises TypeError (string indices must be integers).
        """
        if isinstance(raw, dict):
            return [raw]
        if not raw:
            return []
        first = raw[0]
        if isinstance(first, list):
            return first
        if isinstance(first, dict):
            return list(raw)
        return list(raw)

    def _predict_emotion_pipeline(self, text: str) -> Dict[str, float]:
        """Get emotion scores using pipeline API."""
        outputs = self._normalize_hf_classification_scores(self._emotion_pipe(text))
        return {item["label"]: item["score"] for item in outputs}

    def _predict_emotion_direct(self, text: str) -> Dict[str, float]:
        """Get emotion scores using direct model inference."""
        inputs = self._emotion_tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            max_length=512,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            logits = self._emotion_model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

        return {label: float(prob) for label, prob in zip(self.EMOTION_LABELS, probs)}

    def _predict_sentiment_pipeline(self, text: str) -> Dict[str, float]:
        """Get sentiment scores using pipeline API."""
        outputs = self._normalize_hf_classification_scores(self._sentiment_pipe(text))
        return {item["label"]: item["score"] for item in outputs}

    def _predict_sentiment_direct(self, text: str) -> Dict[str, float]:
        """Get sentiment scores using direct model inference."""
        inputs = self._sentiment_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            logits = self._sentiment_model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

        id2label = self._sentiment_model.config.id2label
        return {id2label[i]: float(probs[i]) for i in range(len(probs))}

    def analyze(self, text: str) -> TextAnalysisResult:
        """
        Analyze a single text for emotion and sentiment.

        Args:
            text: Input text string

        Returns:
            TextAnalysisResult with all predictions and scores
        """
        if not text or not isinstance(text, str):
            raise ValueError("Input text must be a non-empty string.")

        # Lazy load on first use
        self._load_emotion()
        self._load_sentiment()

        # Run predictions
        if self.use_pipeline_api:
            emotion_scores = self._predict_emotion_pipeline(text)
            sentiment_scores = self._predict_sentiment_pipeline(text)
        else:
            emotion_scores = self._predict_emotion_direct(text)
            sentiment_scores = self._predict_sentiment_direct(text)

        # Determine top predictions
        emotion_label = max(emotion_scores, key=emotion_scores.get)
        emotion_conf = emotion_scores[emotion_label]

        sentiment_label = max(sentiment_scores, key=sentiment_scores.get)
        sentiment_conf = sentiment_scores[sentiment_label]

        # Derived features for fusion layer
        is_negative_emotion = emotion_label in self.NEGATIVE_EMOTIONS
        is_positive_sentiment = sentiment_label == "POSITIVE"

        return TextAnalysisResult(
            text=text,
            emotion_label=emotion_label,
            emotion_confidence=emotion_conf,
            emotion_scores=emotion_scores,
            sentiment_label=sentiment_label,
            sentiment_confidence=sentiment_conf,
            sentiment_scores=sentiment_scores,
            is_negative_emotion=is_negative_emotion,
            is_positive_sentiment=is_positive_sentiment
        )

    def analyze_batch(self, texts: List[str]) -> List[TextAnalysisResult]:
        """
        Analyze a batch of texts efficiently.

        Args:
            texts: List of input strings

        Returns:
            List of TextAnalysisResult objects
        """
        return [self.analyze(text) for text in texts]

    def get_fusion_vector(self, result: TextAnalysisResult) -> np.ndarray:
        """
        Extract a fixed-length numerical vector for the multimodal fusion layer.

        Returns a 10-dim vector:
          [emotion_anger, emotion_disgust, emotion_fear, emotion_joy,
           emotion_neutral, emotion_sadness, emotion_surprise,
           sentiment_negative, sentiment_positive, mismatch_flag]

        Args:
            result: TextAnalysisResult

        Returns:
            numpy array of shape (10,)
        """
        e = result.emotion_scores
        s = result.sentiment_scores

        # Mismatch flag: negative emotion + positive sentiment
        mismatch = 1.0 if (result.is_negative_emotion and result.is_positive_sentiment) else 0.0

        vector = np.array([
            e.get("anger", 0.0),
            e.get("disgust", 0.0),
            e.get("fear", 0.0),
            e.get("joy", 0.0),
            e.get("neutral", 0.0),
            e.get("sadness", 0.0),
            e.get("surprise", 0.0),
            s.get("NEGATIVE", 0.0),
            s.get("POSITIVE", 0.0),
            mismatch
        ], dtype=np.float32)

        return vector


# =============================================================================
# DEMO / TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("MoodSyncAI - Text Analysis Pipeline Demo")
    print("=" * 60)

    # Initialize (avoid naming this `pipeline` — it shadows transformers.pipeline)
    text_pipeline = TextAnalysisPipeline(use_pipeline_api=True)

    # Test utterances covering different emotional scenarios
    test_utterances = [
        "I love this! Everything is absolutely wonderful today.",
        "I'm fine, everything is going really well.",
        "This is the worst day of my life. I hate everything.",
        "No, I think the project is going really well.",  # Mismatch candidate
        "I'm so angry right now, I can't believe this happened.",
        "I'm not sure how I feel about this.",
        "That's... interesting. I suppose.",
    ]

    print("\nRunning analysis on test utterances...\n")

    for text in test_utterances:
        result = text_pipeline.analyze(text)
        fusion_vec = text_pipeline.get_fusion_vector(result)

        print(f'Text: "{text}"')
        print(f"  → Emotion:    {result.emotion_label:>8} ({result.emotion_confidence:.2%})")
        print(f"  → Sentiment:  {result.sentiment_label:>8} ({result.sentiment_confidence:.2%})")
        print(f"  → Mismatch:   {result.is_negative_emotion and result.is_positive_sentiment}")
        print(f"  → Fusion vec: {fusion_vec.round(3)}")
        print()

    # Show full JSON output for one example
    print("=" * 60)
    print("Full JSON output (last example):")
    print("=" * 60)
    import json
    print(json.dumps(result.to_dict(), indent=2))