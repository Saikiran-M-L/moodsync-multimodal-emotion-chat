"""
MoodSyncAI - Multimodal Fusion Layer
=====================================
Combines visual (facial emotion CNN) and textual (sentiment/emotion Transformer)
predictions into a unified emotional assessment with mismatch detection.

Provides:
  1. SimpleFusion      - rule-based / weighted average (baseline)
  2. LearnedFusionMLP  - small trainable neural network (extended feature)
  3. FusionLayer       - unified interface wrapping both strategies

Author: MoodSyncAI Project
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional, Union, Literal
from dataclasses import dataclass
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent


@dataclass
class FusionResult:
    """Structured output of the multimodal fusion layer."""

    # Fused emotion (7 classes, aligned with both pipelines)
    fused_emotion_label: str
    fused_emotion_confidence: float
    fused_emotion_scores: Dict[str, float]

    # Mismatch detection
    mismatch_detected: bool
    mismatch_confidence: float

    # Individual modality summaries
    visual_dominant: str
    visual_confidence: float
    text_dominant: str
    text_confidence: float
    text_sentiment: str

    # Congruence score (1.0 = perfect alignment, 0.0 = total conflict)
    congruence_score: float

    # Context string for generative question engine
    context_summary: str

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "fused_emotion": {
                "label": self.fused_emotion_label,
                "confidence": round(float(self.fused_emotion_confidence), 4),
                "scores": {k: round(float(v), 4) for k, v in self.fused_emotion_scores.items()}
            },
            "mismatch": {
                "detected": bool(self.mismatch_detected),
                "confidence": round(float(self.mismatch_confidence), 4)
            },
            "modalities": {
                "visual": {
                    "dominant": self.visual_dominant,
                    "confidence": round(float(self.visual_confidence), 4),
                },
                "text": {
                    "dominant": self.text_dominant,
                    "confidence": round(float(self.text_confidence), 4),
                    "sentiment": self.text_sentiment,
                },
            },
            "congruence_score": round(float(self.congruence_score), 4),
            "context_summary": self.context_summary
        }

    def __repr__(self) -> str:
        status = "MISMATCH" if self.mismatch_detected else "ALIGNED"
        return (f"FusionResult({status} | "
                f"fused={self.fused_emotion_label}({self.fused_emotion_confidence:.1%}) | "
                f"congruence={self.congruence_score:.2f})")


# =============================================================================
# 1. SIMPLE FUSION (Rule-Based / Weighted Average)
# =============================================================================

class SimpleFusion:
    """
    Baseline fusion strategy using weighted averaging and heuristic mismatch rules.

    No training required. Fast and interpretable.

    Mismatch heuristic:
      - Visual shows negative emotion (anger, disgust, fear, sadness)
      - Text shows positive sentiment AND neutral/positive emotion
      - OR visual shows positive (joy) + text shows negative sentiment
    """

    EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
    NEGATIVE_EMOTIONS = {"anger", "disgust", "fear", "sadness"}
    POSITIVE_EMOTIONS = {"joy"}
    VISUAL_LABEL_MAP = {
        "Angry": "anger",
        "Disgusted": "disgust",
        "Fearful": "fear",
        "Happy": "joy",
        "Neutral": "neutral",
        "Sad": "sadness",
        "Surprised": "surprise",
    }

    def __init__(
        self,
        visual_weight: float = 0.55,
        text_weight: float = 0.45,
        mismatch_threshold: float = 0.6
    ):
        """
        Args:
            visual_weight: Weight for visual emotion probabilities (0-1)
            text_weight: Weight for text emotion probabilities (0-1)
            mismatch_threshold: Confidence threshold to flag mismatch
        """
        assert abs(visual_weight + text_weight - 1.0) < 1e-6, "Weights must sum to 1.0"
        self.visual_weight = visual_weight
        self.text_weight = text_weight
        self.mismatch_threshold = mismatch_threshold

    def fuse(
        self,
        visual_scores: Dict[str, float],
        text_emotion_scores: Dict[str, float],
        text_sentiment_label: str,
        text_sentiment_confidence: float
    ) -> FusionResult:
        """
        Fuse visual and text predictions.

        Args:
            visual_scores: Dict of 7 emotion probabilities from CNN
            text_emotion_scores: Dict of 7 emotion probabilities from text model
            text_sentiment_label: "POSITIVE" or "NEGATIVE"
            text_sentiment_confidence: Sentiment confidence score

        Returns:
            FusionResult
        """
        visual_scores = self._align_visual_scores(visual_scores)

        # Ensure alignment
        v_scores = np.array([visual_scores.get(e, 0.0) for e in self.EMOTION_LABELS])
        t_scores = np.array([text_emotion_scores.get(e, 0.0) for e in self.EMOTION_LABELS])

        # Weighted average fusion
        fused_probs = self.visual_weight * v_scores + self.text_weight * t_scores
        fused_probs = fused_probs / fused_probs.sum()  # Renormalize

        fused_dict = {e: float(p) for e, p in zip(self.EMOTION_LABELS, fused_probs)}
        fused_label = self.EMOTION_LABELS[int(np.argmax(fused_probs))]
        fused_conf = float(np.max(fused_probs))

        # Dominant predictions per modality
        visual_label = self.EMOTION_LABELS[int(np.argmax(v_scores))]
        visual_conf = float(np.max(v_scores))
        text_label = self.EMOTION_LABELS[int(np.argmax(t_scores))]
        text_conf = float(np.max(t_scores))

        # Mismatch detection
        mismatch, mismatch_conf = self._detect_mismatch(
            visual_label, visual_conf, text_label, text_conf,
            text_sentiment_label, text_sentiment_confidence,
            v_scores, t_scores
        )

        # Congruence score (cosine similarity between emotion distributions)
        congruence = self._congruence(v_scores, t_scores)

        # Context summary for generative component
        context = self._build_context(
            visual_label, text_label, text_sentiment_label,
            mismatch, fused_label
        )

        return FusionResult(
            fused_emotion_label=fused_label,
            fused_emotion_confidence=fused_conf,
            fused_emotion_scores=fused_dict,
            mismatch_detected=mismatch,
            mismatch_confidence=mismatch_conf,
            visual_dominant=visual_label,
            visual_confidence=visual_conf,
            text_dominant=text_label,
            text_confidence=text_conf,
            text_sentiment=text_sentiment_label,
            congruence_score=congruence,
            context_summary=context
        )

    def _align_visual_scores(self, visual_scores: Dict[str, float]) -> Dict[str, float]:
        """Accept either CNN labels (Happy/Sad) or text-aligned labels (joy/sadness)."""
        aligned = {emotion: 0.0 for emotion in self.EMOTION_LABELS}
        for label, score in visual_scores.items():
            key = self.VISUAL_LABEL_MAP.get(label, label)
            if key in aligned:
                aligned[key] = float(score)
        return aligned

    def _detect_mismatch(
        self,
        visual_label: str, visual_conf: float,
        text_label: str, text_conf: float,
        text_sentiment: str, text_sent_conf: float,
        v_scores: np.ndarray, t_scores: np.ndarray
    ) -> Tuple[bool, float]:
        """
        Detect modality mismatch.

        Returns (mismatch_flag, mismatch_confidence)
        """
        # Case 1: Visual negative + Text positive sentiment
        visual_neg_prob = sum(v_scores[self.EMOTION_LABELS.index(e)] for e in self.NEGATIVE_EMOTIONS)
        visual_pos_prob = sum(v_scores[self.EMOTION_LABELS.index(e)] for e in self.POSITIVE_EMOTIONS)

        # Case 2: Visual positive + Text negative sentiment
        text_neg_prob = sum(t_scores[self.EMOTION_LABELS.index(e)] for e in self.NEGATIVE_EMOTIONS)

        mismatch_score = 0.0

        # Strong visual negative + text positive sentiment
        if visual_neg_prob > 0.4 and text_sentiment == "POSITIVE" and text_sent_conf > 0.6:
            mismatch_score = visual_neg_prob * text_sent_conf

        # Strong visual positive + text negative sentiment
        elif visual_pos_prob > 0.4 and text_sentiment == "NEGATIVE" and text_sent_conf > 0.6:
            mismatch_score = visual_pos_prob * text_sent_conf

        # Emotion label disagreement with high confidence on both sides
        elif visual_label != text_label and visual_conf > 0.5 and text_conf > 0.5:
            if (visual_label in self.NEGATIVE_EMOTIONS and text_label in self.POSITIVE_EMOTIONS) or \
               (visual_label in self.POSITIVE_EMOTIONS and text_label in self.NEGATIVE_EMOTIONS):
                mismatch_score = (visual_conf + text_conf) / 2

        detected = bool(mismatch_score > self.mismatch_threshold)
        return detected, float(min(float(mismatch_score), 1.0))

    def _congruence(self, v_scores: np.ndarray, t_scores: np.ndarray) -> float:
        """Compute cosine similarity between visual and text emotion distributions."""
        dot = np.dot(v_scores, t_scores)
        norm = np.linalg.norm(v_scores) * np.linalg.norm(t_scores)
        if norm == 0:
            return 0.0
        return float(dot / norm)

    def _build_context(
        self,
        visual_label: str, text_label: str, text_sentiment: str,
        mismatch: bool, fused_label: str
    ) -> str:
        """Build a context string for the generative question engine."""
        if mismatch:
            if visual_label in self.NEGATIVE_EMOTIONS and text_sentiment == "POSITIVE":
                return (f"User's face shows {visual_label} but their words express "
                        f"positive sentiment. This incongruence suggests they may be "
                        f"masking their true feelings.")
            elif visual_label in self.POSITIVE_EMOTIONS and text_sentiment == "NEGATIVE":
                return (f"User appears {visual_label} visually but their language is "
                        f"negative. They may be using humor or deflection.")
            else:
                return (f"Visual emotion ({visual_label}) and text emotion ({text_label}) "
                        f"are inconsistent. Mixed signals detected.")
        else:
            return (f"Visual and text signals are aligned. User appears genuinely "
                    f"{fused_label}.")


# =============================================================================
# 2. LEARNED FUSION MLP (Extended Feature)
# =============================================================================

class LearnedFusionMLP(nn.Module):
    """
    Small neural network trained to combine visual and text embeddings.

    Architecture:
      Input(16) → Linear(32) → ReLU → Dropout(0.3) → Linear(16) → ReLU → Linear(8)

    Output:
      - 7 emotion logits (softmax → emotion probabilities)
      - 1 mismatch logit (sigmoid → mismatch probability)
    """

    def __init__(
        self,
        visual_dim: int = 7,
        text_emotion_dim: int = 7,
        text_sentiment_dim: int = 2,
        hidden_dim: int = 32,
        dropout: float = 0.3
    ):
        super().__init__()

        input_dim = visual_dim + text_emotion_dim + text_sentiment_dim  # 16

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
        )

        self.emotion_head = nn.Linear(hidden_dim // 2, 7)
        self.mismatch_head = nn.Linear(hidden_dim // 2, 1)

    def forward(self, visual_vec, text_emotion_vec, text_sentiment_vec):
        """
        Args:
            visual_vec: (B, 7) visual emotion probabilities
            text_emotion_vec: (B, 7) text emotion probabilities
            text_sentiment_vec: (B, 2) text sentiment probabilities [neg, pos]

        Returns:
            emotion_logits: (B, 7)
            mismatch_logit: (B, 1)
        """
        x = torch.cat([visual_vec, text_emotion_vec, text_sentiment_vec], dim=-1)
        features = self.network(x)

        emotion_logits = self.emotion_head(features)
        mismatch_logit = self.mismatch_head(features)

        return emotion_logits, mismatch_logit


class LearnedFusion:
    """
    Wrapper for the learned MLP fusion with training and inference.

    Can be trained on synthetic or labeled data, then saved/loaded.
    model_path and save() accept str or pathlib.Path.
    """

    EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
    NEGATIVE_EMOTIONS = {"anger", "disgust", "fear", "sadness"}
    POSITIVE_EMOTIONS = {"joy"}
    VISUAL_LABEL_MAP = SimpleFusion.VISUAL_LABEL_MAP

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        device: str = "cpu",
        mismatch_threshold: float = 0.5
    ):
        self.device = torch.device(device)
        self.mismatch_threshold = mismatch_threshold
        self.model = LearnedFusionMLP().to(self.device)

        weights_path = Path(model_path) if model_path is not None else None
        if weights_path is not None and weights_path.exists():
            self.model.load_state_dict(torch.load(str(weights_path), map_location=self.device))
            print(f"[LearnedFusion] Loaded trained model from {weights_path}")
        else:
            print("[LearnedFusion] Using untrained model. Call train() or use synthetic weights.")

        self.model.eval()

    def fuse(
        self,
        visual_scores: Dict[str, float],
        text_emotion_scores: Dict[str, float],
        text_sentiment_label: str,
        text_sentiment_confidence: float,
        text_sentiment_scores: Optional[Dict[str, float]] = None
    ) -> FusionResult:
        """
        Fuse using the learned MLP.
        """
        visual_scores = self._align_visual_scores(visual_scores)

        # Build input vectors
        v_vec = torch.tensor([visual_scores.get(e, 0.0) for e in self.EMOTION_LABELS], dtype=torch.float32)
        t_emo_vec = torch.tensor([text_emotion_scores.get(e, 0.0) for e in self.EMOTION_LABELS], dtype=torch.float32)

        if text_sentiment_scores:
            t_sent_vec = torch.tensor([text_sentiment_scores.get("NEGATIVE", 0.0), 
                                        text_sentiment_scores.get("POSITIVE", 0.0)], dtype=torch.float32)
        else:
            # One-hot from label
            sent_prob = text_sentiment_confidence
            if text_sentiment_label == "POSITIVE":
                t_sent_vec = torch.tensor([1 - sent_prob, sent_prob], dtype=torch.float32)
            else:
                t_sent_vec = torch.tensor([sent_prob, 1 - sent_prob], dtype=torch.float32)

        # Add batch dimension
        v_vec = v_vec.unsqueeze(0).to(self.device)
        t_emo_vec = t_emo_vec.unsqueeze(0).to(self.device)
        t_sent_vec = t_sent_vec.unsqueeze(0).to(self.device)

        with torch.no_grad():
            emotion_logits, mismatch_logit = self.model(v_vec, t_emo_vec, t_sent_vec)

        emotion_probs = F.softmax(emotion_logits, dim=-1).cpu().numpy()[0]
        mismatch_prob = torch.sigmoid(mismatch_logit).cpu().item()

        fused_dict = {e: float(p) for e, p in zip(self.EMOTION_LABELS, emotion_probs)}
        fused_label = self.EMOTION_LABELS[int(np.argmax(emotion_probs))]
        fused_conf = float(np.max(emotion_probs))

        # Dominant per modality
        v_scores = np.array([visual_scores.get(e, 0.0) for e in self.EMOTION_LABELS])
        t_scores = np.array([text_emotion_scores.get(e, 0.0) for e in self.EMOTION_LABELS])

        visual_label = self.EMOTION_LABELS[int(np.argmax(v_scores))]
        visual_conf = float(np.max(v_scores))
        text_label = self.EMOTION_LABELS[int(np.argmax(t_scores))]
        text_conf = float(np.max(t_scores))

        # Congruence
        congruence = self._congruence(v_scores, t_scores)

        # Mismatch
        detected = mismatch_prob > self.mismatch_threshold

        # Context
        context = self._build_context(visual_label, text_label, text_sentiment_label, detected, fused_label)

        return FusionResult(
            fused_emotion_label=fused_label,
            fused_emotion_confidence=fused_conf,
            fused_emotion_scores=fused_dict,
            mismatch_detected=detected,
            mismatch_confidence=mismatch_prob,
            visual_dominant=visual_label,
            visual_confidence=visual_conf,
            text_dominant=text_label,
            text_confidence=text_conf,
            text_sentiment=text_sentiment_label,
            congruence_score=congruence,
            context_summary=context
        )

    def _align_visual_scores(self, visual_scores: Dict[str, float]) -> Dict[str, float]:
        aligned = {emotion: 0.0 for emotion in self.EMOTION_LABELS}
        for label, score in visual_scores.items():
            key = self.VISUAL_LABEL_MAP.get(label, label)
            if key in aligned:
                aligned[key] = float(score)
        return aligned

    def _congruence(self, v_scores: np.ndarray, t_scores: np.ndarray) -> float:
        dot = np.dot(v_scores, t_scores)
        norm = np.linalg.norm(v_scores) * np.linalg.norm(t_scores)
        return float(dot / norm) if norm > 0 else 0.0

    def _build_context(self, visual_label, text_label, text_sentiment, mismatch, fused_label):
        if mismatch:
            if visual_label in self.NEGATIVE_EMOTIONS and text_sentiment == "POSITIVE":
                return (f"User's face shows {visual_label} but their words express positive sentiment. "
                        f"This incongruence suggests masking.")
            else:
                return f"Mixed signals: visual={visual_label}, text={text_label}."
        return f"Aligned signals. User appears {fused_label}."

    def train_synthetic(self, epochs: int = 100, lr: float = 0.001):
        """
        Train on synthetic data for demonstration.
        In production, use real labeled multimodal data.
        """
        print(f"[LearnedFusion] Training on synthetic data for {epochs} epochs...")

        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion_emo = nn.CrossEntropyLoss()
        criterion_mis = nn.BCEWithLogitsLoss()

        np.random.seed(42)
        torch.manual_seed(42)

        for epoch in range(epochs):
            # Generate synthetic batch
            batch_size = 32

            # Random visual + text vectors
            v_batch = torch.rand(batch_size, 7).softmax(dim=-1)
            t_emo_batch = torch.rand(batch_size, 7).softmax(dim=-1)
            t_sent_batch = torch.rand(batch_size, 2).softmax(dim=-1)

            # Synthetic targets: if visual and text agree → same emotion, no mismatch
            # If disagree → fused = average, mismatch = 1
            fused_emo = (v_batch + t_emo_batch) / 2
            target_emo = fused_emo.argmax(dim=-1)

            # Mismatch: high when sentiment conflicts with visual
            visual_neg = v_batch[:, [0, 2, 5]].sum(dim=-1)  # anger, fear, sadness
            text_pos = t_sent_batch[:, 1]
            target_mis = (visual_neg * text_pos > 0.3).float().unsqueeze(-1)

            v_batch = v_batch.to(self.device)
            t_emo_batch = t_emo_batch.to(self.device)
            t_sent_batch = t_sent_batch.to(self.device)
            target_emo = target_emo.to(self.device)
            target_mis = target_mis.to(self.device)

            optimizer.zero_grad()
            emo_logits, mis_logits = self.model(v_batch, t_emo_batch, t_sent_batch)

            loss_emo = criterion_emo(emo_logits, target_emo)
            loss_mis = criterion_mis(mis_logits, target_mis)
            loss = loss_emo + loss_mis

            loss.backward()
            optimizer.step()

            if (epoch + 1) % 20 == 0:
                print(f"  Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

        self.model.eval()
        print("[LearnedFusion] Synthetic training complete.")

    def save(self, path: Union[str, Path]):
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), str(out))
        print(f"[LearnedFusion] Model saved to {out}")


# =============================================================================
# 3. UNIFIED FUSION LAYER
# =============================================================================

class FusionLayer:
    """
    Unified interface for multimodal fusion.

    Can switch between SimpleFusion (rule-based) and LearnedFusion (MLP)
    via the `strategy` parameter.

    Usage:
        >>> layer = FusionLayer(strategy="simple")
        >>> result = layer.fuse(visual_result, text_result)
        >>> print(result.mismatch_detected)
    """

    def __init__(
        self,
        strategy: Literal["simple", "learned"] = "simple",
        learned_model_path: Optional[Union[str, Path]] = None,
        device: str = "cpu",
        **kwargs
    ):
        """
        Args:
            strategy: "simple" or "learned"
            learned_model_path: Path to trained MLP weights (.pth file); str or Path
            device: "cpu" or "cuda" (for learned strategy)
            **kwargs: Passed to SimpleFusion (visual_weight, text_weight, etc.)
        """
        self.strategy_name = strategy

        if strategy == "simple":
            self.strategy = SimpleFusion(**kwargs)
        elif strategy == "learned":
            self.strategy = LearnedFusion(model_path=learned_model_path, device=device)
        else:
            raise ValueError(f"Unknown strategy: {strategy}. Choose 'simple' or 'learned'.")

        print(f"[FusionLayer] Initialized with '{strategy}' strategy (src_dir={SRC_DIR})")

    def fuse(
        self,
        visual_result,
        text_result
    ) -> FusionResult:
        """
        Fuse visual and text analysis results.

        Args:
            visual_result: VisualAnalysisResult (from visual_emotion_cnn.py)
            text_result: TextAnalysisResult (from text_analysis_pipeline.py)

        Returns:
            FusionResult
        """
        if self.strategy_name == "simple":
            return self.strategy.fuse(
                visual_scores=visual_result.scores,
                text_emotion_scores=text_result.emotion_scores,
                text_sentiment_label=text_result.sentiment_label,
                text_sentiment_confidence=text_result.sentiment_confidence
            )
        else:
            return self.strategy.fuse(
                visual_scores=visual_result.scores,
                text_emotion_scores=text_result.emotion_scores,
                text_sentiment_label=text_result.sentiment_label,
                text_sentiment_confidence=text_result.sentiment_confidence,
                text_sentiment_scores=text_result.sentiment_scores
            )

    def train_learned(self, epochs: int = 100):
        """Train the learned MLP on synthetic data."""
        if self.strategy_name != "learned":
            raise RuntimeError("Only available for 'learned' strategy")
        self.strategy.train_synthetic(epochs=epochs)

    def save_learned(self, path: Union[str, Path]):
        """Save trained learned MLP weights."""
        if self.strategy_name != "learned":
            raise RuntimeError("Only available for 'learned' strategy")
        self.strategy.save(path)


# =============================================================================
# DEMO / TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MoodSyncAI - Multimodal Fusion Layer Demo")
    print("=" * 70)

    # Mock data simulating real pipeline outputs

    # Scenario 1: MISMATCH - Sad face, Positive words
    print("\n--- Scenario 1: MISMATCH (Sad face + Positive text) ---")

    visual_scores_1 = {
        "anger": 0.05, "disgust": 0.02, "fear": 0.10,
        "joy": 0.03, "neutral": 0.15, "sadness": 0.62, "surprise": 0.03
    }
    text_emotion_1 = {
        "anger": 0.01, "disgust": 0.01, "fear": 0.02,
        "joy": 0.15, "neutral": 0.78, "sadness": 0.02, "surprise": 0.01
    }
    text_sentiment_1 = "POSITIVE"
    text_sent_conf_1 = 0.85

    # Simple fusion
    simple = SimpleFusion(visual_weight=0.55, text_weight=0.45)
    result_simple = simple.fuse(visual_scores_1, text_emotion_1, text_sentiment_1, text_sent_conf_1)
    print(f"Simple:  {result_simple}")
    print(f"Context: {result_simple.context_summary}")

    # Learned fusion (untrained demo - will show random-ish output)
    print("\n--- Learned Fusion (untrained) ---")
    learned = LearnedFusion(device="cpu")
    result_learned = learned.fuse(visual_scores_1, text_emotion_1, text_sentiment_1, text_sent_conf_1)
    print(f"Learned: {result_learned}")

    # Train learned model quickly
    print("\n--- Training Learned Fusion on synthetic data ---")
    learned.train_synthetic(epochs=100)
    result_learned_trained = learned.fuse(visual_scores_1, text_emotion_1, text_sentiment_1, text_sent_conf_1)
    print(f"Trained: {result_learned_trained}")

    # Scenario 2: ALIGNED - Happy face, Positive words
    print("\n--- Scenario 2: ALIGNED (Happy face + Positive text) ---")

    visual_scores_2 = {
        "anger": 0.02, "disgust": 0.01, "fear": 0.03,
        "joy": 0.75, "neutral": 0.12, "sadness": 0.04, "surprise": 0.03
    }
    text_emotion_2 = {
        "anger": 0.01, "disgust": 0.01, "fear": 0.02,
        "joy": 0.68, "neutral": 0.20, "sadness": 0.05, "surprise": 0.03
    }
    text_sentiment_2 = "POSITIVE"
    text_sent_conf_2 = 0.92

    result_aligned = simple.fuse(visual_scores_2, text_emotion_2, text_sentiment_2, text_sent_conf_2)
    print(f"Simple:  {result_aligned}")
    print(f"Context: {result_aligned.context_summary}")

    # Unified FusionLayer demo
    print("\n--- Unified FusionLayer Demo ---")

    # Mock result objects (simulating real pipeline outputs)
    class MockVisualResult:
        def __init__(self, scores):
            self.scores = scores

    class MockTextResult:
        def __init__(self, emo_scores, sent_label, sent_conf, sent_scores):
            self.emotion_scores = emo_scores
            self.sentiment_label = sent_label
            self.sentiment_confidence = sent_conf
            self.sentiment_scores = sent_scores

    mock_visual = MockVisualResult(visual_scores_1)
    mock_text = MockTextResult(text_emotion_1, text_sentiment_1, text_sent_conf_1, 
                               {"NEGATIVE": 0.15, "POSITIVE": 0.85})

    layer = FusionLayer(strategy="simple", visual_weight=0.6, text_weight=0.4)
    fused = layer.fuse(mock_visual, mock_text)
    print(f"Unified: {fused}")

    # JSON output
    print("\n--- JSON Output ---")
    import json
    print(json.dumps(fused.to_dict(), indent=2))
