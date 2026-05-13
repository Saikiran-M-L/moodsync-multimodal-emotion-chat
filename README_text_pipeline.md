# Text Analysis Pipeline

## Overview
This module provides unified **emotion** and **sentiment** analysis for the MoodSyncAI multimodal chat buddy.

## Models Used

| Model | Task | Classes | Source |
|-------|------|---------|--------|
| `j-hartmann/emotion-english-distilroberta-base` | Emotion Classification | 7 (anger, disgust, fear, joy, neutral, sadness, surprise) | [HuggingFace](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) |
| `distilbert-base-uncased-finetuned-sst-2-english` | Sentiment Classification | 2 (NEGATIVE, POSITIVE) | [HuggingFace](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) |

## Installation

```bash
pip install -r requirements_text_pipeline.txt
```

## Usage

### Basic Single-Text Analysis

```python
from text_analysis_pipeline import TextAnalysisPipeline

# Initialize (models download on first run ~250MB total)
pipe = TextAnalysisPipeline(device="cpu")

# Analyze text
result = pipe.analyze("I'm fine, everything is going really well.")

print(result.emotion_label)      # e.g., "neutral"
print(result.sentiment_label)    # e.g., "POSITIVE"
print(result.emotion_confidence) # e.g., 0.82
```

### Output Structure

```python
TextAnalysisResult(
    text="I'm fine, everything is going really well.",
    emotion_label="neutral",
    emotion_confidence=0.8234,
    emotion_scores={
        "anger": 0.0044,
        "disgust": 0.0016,
        "fear": 0.0004,
        "joy": 0.0972,
        "neutral": 0.8234,
        "sadness": 0.0021,
        "surprise": 0.0085
    },
    sentiment_label="POSITIVE",
    sentiment_confidence=0.9876,
    sentiment_scores={
        "NEGATIVE": 0.0124,
        "POSITIVE": 0.9876
    },
    is_negative_emotion=False,
    is_positive_sentiment=True
)
```

### Fusion Vector for Multimodal Layer

```python
# Returns a 10-dim numpy array for the fusion MLP
vector = pipe.get_fusion_vector(result)
# [anger, disgust, fear, joy, neutral, sadness, surprise, neg_sent, pos_sent, mismatch_flag]
```

### Batch Processing

```python
texts = ["I love this!", "I hate this.", "I'm fine."]
results = pipe.analyze_batch(texts)
```

## API Modes

- **Pipeline API** (`use_pipeline_api=True`): Simpler, handles tokenization automatically. Good for prototyping.
- **Direct API** (`use_pipeline_api=False`): Manual tokenization + model forward pass. Slightly faster, more control.

## Integration with Streamlit

```python
import streamlit as st
from text_analysis_pipeline import TextAnalysisPipeline

@st.cache_resource
def load_text_pipeline():
    return TextAnalysisPipeline(device="cpu")

text_pipe = load_text_pipeline()
user_input = st.text_input("Your response:")
if user_input:
    result = text_pipe.analyze(user_input)
    st.write(f"Emotion: {result.emotion_label}")
    st.write(f"Sentiment: {result.sentiment_label}")
```

## Files

| File | Description |
|------|-------------|
| `text_analysis_pipeline.py` | Main module with `TextAnalysisPipeline` class |
| `requirements_text_pipeline.txt` | Dependencies |
| `README_text_pipeline.md` | This file |
