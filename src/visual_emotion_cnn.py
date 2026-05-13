"""
MoodSyncAI - Visual Emotion CNN Pipeline
=========================================
Facial emotion recognition module using the CNN architecture from emotions.py.
Wrapped for easy integration with Streamlit and the multimodal fusion layer.

Models:
  - Custom Keras CNN (from emotions.py) trained on FER-2013
  - 7 classes: Angry, Disgusted, Fearful, Happy, Neutral, Sad, Surprised

Author: MoodSyncAI Project
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional, Union
from dataclasses import dataclass
from collections import deque

# Suppress TF warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Dropout, Flatten, Conv2D, MaxPooling2D, Input
)
from tensorflow.keras.optimizers import Adam


@dataclass
class VisualAnalysisResult:
    """Structured output for a single visual emotion analysis."""

    # Top prediction
    emotion_label: str
    confidence: float

    # All class probabilities
    scores: Dict[str, float]

    # Face location in frame
    face_box: Optional[Tuple[int, int, int, int]]  # (x, y, w, h)

    # Whether a face was detected
    face_detected: bool

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "emotion_label": self.emotion_label,
            "confidence": round(self.confidence, 4),
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
            "face_box": self.face_box,
            "face_detected": self.face_detected
        }

    def __repr__(self) -> str:
        if self.face_detected:
            return (f"VisualAnalysisResult("
                    f"emotion={self.emotion_label} ({self.confidence:.2%}), "
                    f"face_box={self.face_box})")
        return "VisualAnalysisResult(face_detected=False)"


class VisualEmotionCNN:
    """
    Facial emotion recognition CNN based on the FER-2013 architecture.

    Wraps the Keras model from emotions.py into a clean, reusable class
    that outputs full probability distributions for the fusion layer.

    Usage:
        >>> cnn = VisualEmotionCNN(weights_path="model.weights.h5")
        >>> result = cnn.predict_frame(frame)  # BGR numpy array from OpenCV
        >>> print(result.scores)
        {"Angry": 0.02, "Happy": 0.75, ...}
    """

    # Emotion labels (alphabetical order, matching the model output)
    EMOTION_LABELS = ["Angry", "Disgusted", "Fearful", "Happy", "Neutral", "Sad", "Surprised"]

    # Mapping to align with text pipeline labels
    TEXT_PIPELINE_MAP = {
        "Angry": "anger",
        "Disgusted": "disgust",
        "Fearful": "fear",
        "Happy": "joy",
        "Neutral": "neutral",
        "Sad": "sadness",
        "Surprised": "surprise"
    }

    # Negative emotions for mismatch detection
    NEGATIVE_EMOTIONS = {"Angry", "Disgusted", "Fearful", "Sad"}

    def __init__(
        self,
        weights_path: Union[str, Path] = "model.weights.h5",
        cascade_path: Union[str, Path] = "haarcascade_frontalface_default.xml",
        input_shape: Tuple[int, int, int] = (48, 48, 1),
        confidence_threshold: float = 0.5
    ):
        """
        Initialize the visual emotion CNN.

        Args:
            weights_path: Path to trained model weights (.h5 file from emotions.py)
            cascade_path: Path to Haar Cascade XML for face detection
            input_shape: Model input shape (48, 48, 1) for FER-2013
            confidence_threshold: Minimum confidence to consider a detection valid
        """
        self.weights_path = self._resolve_path(weights_path)
        self.cascade_path = self._resolve_path(cascade_path)
        self.input_shape = input_shape
        self.confidence_threshold = confidence_threshold

        # Build and load model
        self.model = self._build_model()
        self._load_weights()

        # Load face detector
        self._load_face_detector()

        # Emotion history for timeline (optional)
        self.emotion_history: deque = deque(maxlen=100)

        print(f"[VisualEmotionCNN] Loaded (weights={self.weights_path}, device={'GPU' if tf.config.list_physical_devices('GPU') else 'CPU'})")

    @staticmethod
    def _resolve_path(path: Union[str, Path]) -> Path:
        """Resolve paths from either the current working directory or this module directory."""
        candidate = Path(path)
        if candidate.is_absolute() or candidate.exists():
            return candidate

        module_relative = Path(__file__).resolve().parent / candidate
        return module_relative if module_relative.exists() else candidate

    def _build_model(self) -> Sequential:
        """Build the CNN architecture (identical to emotions.py)."""
        model = Sequential([
            Input(shape=self.input_shape),

            Conv2D(32, kernel_size=(3, 3), activation='relu'),
            Conv2D(64, kernel_size=(3, 3), activation='relu'),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),

            Conv2D(128, kernel_size=(3, 3), activation='relu'),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(128, kernel_size=(3, 3), activation='relu'),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),

            Flatten(),
            Dense(1024, activation='relu'),
            Dropout(0.5),
            Dense(7, activation='softmax')
        ])

        # Compile (needed even for inference)
        model.compile(
            loss='categorical_crossentropy',
            optimizer=Adam(learning_rate=0.0001),
            metrics=['accuracy']
        )

        return model

    def _load_weights(self):
        """Load trained weights."""
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found: {self.weights_path}\n"
                f"Train first: python emotions.py --mode train"
            )
        self.model.load_weights(str(self.weights_path))
        print(f"[VisualEmotionCNN] Weights loaded from {self.weights_path}")

    def _load_face_detector(self):
        """Load Haar Cascade face detector."""
        if not self.cascade_path.exists():
            # OpenCV ships cascades under cv2.data (do not `import cv2.data` here — it
            # makes `cv2` a local name; if this branch is skipped, line below raises
            # UnboundLocalError).
            builtin = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if builtin.exists():
                self.cascade_path = builtin
            else:
                raise FileNotFoundError(
                    f"Haar Cascade not found. Download from:\n"
                    f"https://github.com/opencv/opencv/blob/master/data/haarcascades/haarcascade_frontalface_default.xml"
                )

        self.face_cascade = cv2.CascadeClassifier(str(self.cascade_path))
        print(f"[VisualEmotionCNN] Face detector loaded")

    def preprocess_face(self, face_roi: np.ndarray) -> np.ndarray:
        """
        Preprocess a face ROI for model input.

        Args:
            face_roi: Grayscale face region from OpenCV

        Returns:
            Normalized (1, 48, 48, 1) numpy array
        """
        resized = cv2.resize(face_roi, (48, 48))
        normalized = resized / 255.0
        batched = np.expand_dims(np.expand_dims(normalized, -1), 0)
        return batched

    def predict_face(self, face_roi: np.ndarray) -> Dict[str, float]:
        """
        Predict emotion probabilities for a pre-cropped face.

        Args:
            face_roi: Grayscale face image (any size, will be resized to 48x48)

        Returns:
            Dictionary of {emotion: probability}
        """
        processed = self.preprocess_face(face_roi)
        probs = self.model.predict(processed, verbose=0)[0]
        return {label: float(p) for label, p in zip(self.EMOTION_LABELS, probs)}

    def detect_faces(self, frame: np.ndarray) -> list:
        """
        Detect faces in a BGR frame using Haar Cascade.

        Args:
            frame: BGR image from OpenCV/webcam

        Returns:
            List of (x, y, w, h) tuples
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(48, 48)
        )
        return faces

    def predict_frame(
        self,
        frame: np.ndarray,
        return_largest_face: bool = True
    ) -> VisualAnalysisResult:
        """
        Analyze a full frame: detect face(s) and predict emotion.

        Args:
            frame: BGR image from OpenCV/webcam
            return_largest_face: If multiple faces, analyze the largest one

        Returns:
            VisualAnalysisResult with all predictions
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detect_faces(frame)

        if len(faces) == 0:
            return VisualAnalysisResult(
                emotion_label="none",
                confidence=0.0,
                scores={label: 0.0 for label in self.EMOTION_LABELS},
                face_box=None,
                face_detected=False
            )

        # Select face(s) to analyze
        if return_largest_face:
            # Pick the largest face by area
            faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
            faces = [faces[0]]

        # Analyze the selected face
        x, y, w, h = faces[0]
        face_roi = gray[y:y + h, x:x + w]
        scores = self.predict_face(face_roi)

        # Determine top emotion
        top_emotion = max(scores, key=scores.get)
        top_conf = scores[top_emotion]

        # Store in history
        self.emotion_history.append({
            "emotion": top_emotion,
            "confidence": top_conf,
            "scores": scores
        })

        return VisualAnalysisResult(
            emotion_label=top_emotion,
            confidence=top_conf,
            scores=scores,
            face_box=(int(x), int(y), int(w), int(h)),
            face_detected=True
        )

    def predict_frame_all_faces(self, frame: np.ndarray) -> list:
        """
        Analyze ALL faces in a frame. Returns list of VisualAnalysisResult.
        Useful for group emotion analysis.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detect_faces(frame)
        results = []

        for (x, y, w, h) in faces:
            face_roi = gray[y:y + h, x:x + w]
            scores = self.predict_face(face_roi)
            top_emotion = max(scores, key=scores.get)

            results.append(VisualAnalysisResult(
                emotion_label=top_emotion,
                confidence=scores[top_emotion],
                scores=scores,
                face_box=(int(x), int(y), int(w), int(h)),
                face_detected=True
            ))

        return results

    def get_fusion_vector(self, result: VisualAnalysisResult) -> np.ndarray:
        """
        Extract a fixed-length numerical vector for the multimodal fusion layer.

        Returns a 7-dim vector aligned with text pipeline emotion order:
          [anger, disgust, fear, joy, neutral, sadness, surprise]

        Args:
            result: VisualAnalysisResult

        Returns:
            numpy array of shape (7,)
        """
        # Map visual labels to text pipeline labels
        aligned_scores = {v: 0.0 for v in self.TEXT_PIPELINE_MAP.values()}

        for visual_label, score in result.scores.items():
            text_label = self.TEXT_PIPELINE_MAP[visual_label]
            aligned_scores[text_label] = score

        vector = np.array([
            aligned_scores["anger"],
            aligned_scores["disgust"],
            aligned_scores["fear"],
            aligned_scores["joy"],
            aligned_scores["neutral"],
            aligned_scores["sadness"],
            aligned_scores["surprise"]
        ], dtype=np.float32)

        return vector

    def is_negative_emotion(self, result: VisualAnalysisResult) -> bool:
        """Check if the detected emotion is negative (for mismatch detection)."""
        return result.emotion_label in self.NEGATIVE_EMOTIONS

    def draw_result_on_frame(
        self,
        frame: np.ndarray,
        result: VisualAnalysisResult,
        show_all_scores: bool = False
    ) -> np.ndarray:
        """
        Draw emotion label and bounding box on frame for visualization.

        Args:
            frame: Original BGR frame
            result: VisualAnalysisResult
            show_all_scores: If True, show all 7 emotion probabilities

        Returns:
            Annotated frame
        """
        annotated = frame.copy()

        if not result.face_detected:
            cv2.putText(annotated, "No face detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return annotated

        x, y, w, h = result.face_box

        # Draw bounding box
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Draw top emotion label
        label_text = f"{result.emotion_label}: {result.confidence:.1%}"
        cv2.putText(annotated, label_text, (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Optionally draw all scores
        if show_all_scores:
            sorted_scores = sorted(result.scores.items(), key=lambda x: x[1], reverse=True)
            for i, (emotion, score) in enumerate(sorted_scores[:3]):
                text = f"{emotion}: {score:.2%}"
                cv2.putText(annotated, text, (x, y + h + 20 + i * 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return annotated

    def get_emotion_timeline(self) -> list:
        """Return the history of emotion predictions for timeline visualization."""
        return list(self.emotion_history)


# =============================================================================
# STREAMLIT INTEGRATION HELPER
# =============================================================================

def create_streamlit_visual_component(cnn: VisualEmotionCNN):
    """
    Example of how to use VisualEmotionCNN in Streamlit.
    Copy this into your main app.py.
    """
    import streamlit as st

    st.subheader("Visual Emotion Analysis")

    # Camera input
    camera_image = st.camera_input("Capture your face")

    if camera_image is not None:
        # Convert to OpenCV format
        file_bytes = np.asarray(bytearray(camera_image.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        # Analyze
        result = cnn.predict_frame(frame)

        if result.face_detected:
            # Draw on frame
            annotated = cnn.draw_result_on_frame(frame, result, show_all_scores=True)
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            st.image(annotated_rgb, caption="Detected Face & Emotion")

            # Show scores as bar chart
            st.bar_chart(result.scores)

            # Show fusion vector
            fusion_vec = cnn.get_fusion_vector(result)
            st.write("Fusion vector (aligned with text pipeline):", fusion_vec.round(3))
        else:
            st.warning("No face detected. Please position your face in the camera.")


# =============================================================================
# DEMO / TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("MoodSyncAI - Visual Emotion CNN Pipeline Demo")
    print("=" * 60)
    print()
    print("NOTE: This demo requires:")
    print("  1. Trained model weights at ./model.weights.h5")
    print("  2. Haar Cascade at ./haarcascade_frontalface_default.xml")
    print("  3. A webcam for live capture")
    print()

    # Check if weights exist
    if not VisualEmotionCNN._resolve_path("model.weights.h5").exists():
        print("[!] model.weights.h5 not found. Train first with:")
        print("    python emotions.py --mode train")
        print()
        print("Running architecture test only (no weights loaded)...")

        # Build model without weights for architecture verification
        cnn = VisualEmotionCNN.__new__(VisualEmotionCNN)
        cnn.model = cnn._build_model()
        cnn.model.summary()

        # Test with random input
        dummy_face = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        processed = cnn.preprocess_face(dummy_face)
        print(f"\nPreprocessed shape: {processed.shape}")

        probs = cnn.model.predict(processed, verbose=0)[0]
        print(f"Output shape: {probs.shape}")
        print(f"Sample output: {dict(zip(VisualEmotionCNN.EMOTION_LABELS, probs.round(4)))}")

    else:
        # Full demo with webcam
        cnn = VisualEmotionCNN(weights_path="model.weights.h5")

        print("\nStarting webcam demo... Press 'q' to quit")
        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            result = cnn.predict_frame(frame)
            annotated = cnn.draw_result_on_frame(frame, result, show_all_scores=True)

            # Show fusion vector in console
            if result.face_detected:
                fusion = cnn.get_fusion_vector(result)
                print(f"\rEmotion: {result.emotion_label:>10} | Fusion: {fusion.round(2)}", end="")

            cv2.imshow("MoodSyncAI - Visual Emotion", annotated)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print("\n\nDemo ended.")
