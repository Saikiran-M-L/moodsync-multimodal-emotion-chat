# Multimodal Fusion Layer

## Overview
Combines visual (facial emotion CNN) and textual (sentiment/emotion Transformer) 
predictions into a unified assessment with mismatch detection.

Provides **two strategies**:
1. **SimpleFusion** — rule-based weighted average (baseline, no training)
2. **LearnedFusionMLP** — small trainable neural network (extended feature)

## Architecture

```
Visual CNN (7-dim) ──┐
                     ├──→ Fusion ──→ Fused Emotion (7 classes) + Mismatch Flag
Text Emo (7-dim) ────┤      ↑
Text Sent (2-dim) ───┘   Simple (weights) or Learned (MLP)
```

## Usage

### 1. Simple Fusion (No Training Required)

```python
from fusion_layer import FusionLayer
from visual_emotion_cnn import VisualEmotionCNN
from text_analysis_pipeline import TextAnalysisPipeline

# Load pipelines
cnn = VisualEmotionCNN(weights_path="model.weights.h5")
text_pipe = TextAnalysisPipeline(device="cpu")

# Create fusion layer
fusion = FusionLayer(strategy="simple", visual_weight=0.55, text_weight=0.45)

# Analyze
frame = cv2.imread("face.jpg")
v_result = cnn.predict_frame(frame)
t_result = text_pipe.analyze("I'm fine, everything is great.")

# Fuse
fused = fusion.fuse(v_result, t_result)

print(fused.mismatch_detected)   # True / False
print(fused.fused_emotion_label) # "sadness"
print(fused.context_summary)     # "User's face shows sadness but their words..."
```

### 2. Learned Fusion MLP (Extended Feature)

```python
# Initialize untrained MLP
fusion = FusionLayer(strategy="learned", device="cpu")

# Train on synthetic data (for demo)
fusion.train_learned(epochs=100)

# Save weights
fusion.save_learned("fusion_mlp.pth")

# Later: load trained model
fusion = FusionLayer(strategy="learned", learned_model_path="fusion_mlp.pth")
```

### 3. Switch Strategies

```python
# Start with simple, upgrade to learned later
fusion = FusionLayer(strategy="simple")
# ... later ...
fusion = FusionLayer(strategy="learned", learned_model_path="fusion_mlp.pth")
```

## Output Structure

```python
FusionResult(
    fused_emotion_label="sadness",
    fused_emotion_confidence=0.58,
    fused_emotion_scores={
        "anger": 0.03, "disgust": 0.01, "fear": 0.06,
        "joy": 0.09, "neutral": 0.20, "sadness": 0.58, "surprise": 0.03
    },
    mismatch_detected=True,
    mismatch_confidence=0.73,
    visual_dominant="sadness",
    visual_confidence=0.62,
    text_dominant="neutral",
    text_confidence=0.78,
    text_sentiment="POSITIVE",
    congruence_score=0.34,
    context_summary="User's face shows sadness but their words express positive sentiment."
)
```

## Mismatch Detection Logic

### SimpleFusion Heuristics
A mismatch is flagged when:
- **Visual negative** (anger/fear/sadness/disgust) + **Text positive sentiment** with high confidence
- **Visual positive** (joy) + **Text negative sentiment** with high confidence
- **High-confidence disagreement** between visual and text emotion labels

### Congruence Score
Cosine similarity between visual and text emotion probability distributions:
- `1.0` = perfect alignment
- `0.0` = total conflict

## Files

| File | Description |
|------|-------------|
| `fusion_layer.py` | Main module with SimpleFusion, LearnedFusionMLP, FusionLayer |
| `fusion_mlp.pth` | Trained MLP weights (generated after training) |
