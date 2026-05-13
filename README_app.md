# MoodSyncAI - Full Streamlit Application

## Overview
Complete multimodal emotion-aware chat buddy integrating all four core modules:
- **Visual Emotion CNN** (facial emotion from webcam)
- **Text Analysis Pipeline** (BERT sentiment + emotion)
- **Fusion Layer** (multimodal mismatch detection)
- **Generative Question Engine** (llama3.1:8b via Ollama)

## Screenshots

```
┌─────────────────────────────────────────────────────────────┐
│  🧠 MoodSyncAI                                              │
│  Capture your face, chat, and let MoodSync understand...    │
├──────────────────────────┬──────────────────────────────────┤
│  📷 Visual Emotion       │  💬 Chat                         │
│  [Camera Capture]        │  MoodSync: How are you today?    │
│  [Annotated Face]        │  You: I'm fine                   │
│  [Emotion Bar Chart]     │  MoodSync: [Generated Question]  │
├──────────────────────────┴──────────────────────────────────┤
│  🔗 Fusion & Mismatch Detection                             │
│  Fused: sadness | ⚠️ MISMATCH DETECTED | Congruence: 0.34  │
├─────────────────────────────────────────────────────────────┤
│  🤖 MoodSync's Next Question                                │
│  💬 You say you're fine, but I sense something's weighing   │
│     on you. Want to talk about it?                          │
└─────────────────────────────────────────────────────────────┘
```

## Prerequisites

### 1. Train the CNN
```bash
# Download FER-2013 dataset, organize into data/train/ and data/test/
python emotions.py --mode train
# Creates model.weights.h5
```

### 2. Install Ollama + Pull Model
```bash
# Install Ollama: https://ollama.com
ollama pull llama3.1:8b
ollama serve
```

### 3. Download Haar Cascade (auto-detected if OpenCV installed)
```bash
# Or let the app find it automatically
```

### 4. Install Python Dependencies
```bash
pip install -r requirements.txt
```

## File Structure

```
project/
├── app.py                              # Main Streamlit app ⭐
├── emotions.py                         # CNN training script
├── visual_emotion_cnn.py              # Wrapped CNN class
├── text_analysis_pipeline.py          # BERT text analysis
├── fusion_layer.py                    # Multimodal fusion
├── generative_question_engine.py      # LLM question generator
├── model.weights.h5                           # Trained CNN weights (generated)
├── haarcascade_frontalface_default.xml # Face detector
├── requirements.txt                   # All dependencies
└── README.md                          # This file
```

## Run the App

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`

## How to Use

### 1. Start Session
- Open the app
- Check sidebar for model status (all should be ✅)

### 2. Capture Face
- Click the camera button in the **Visual Emotion** panel
- Position your face clearly
- The app detects your face, draws a bounding box, and shows emotion probabilities

### 3. Chat
- Type a message in the chat input (e.g., "I'm fine, everything is great")
- The app analyzes text sentiment and emotion

### 4. View Fusion
- The **Fusion & Mismatch Detection** panel updates automatically
- Shows fused emotion, mismatch badge (🟢 aligned or 🔴 mismatch), and congruence score

### 5. Generate Question
- Click **"Generate Question"** or it auto-generates
- MoodSync asks an adaptive follow-up based on your emotional state
- The question appears in chat history

### 6. Continue Conversation
- Reply to the question
- Capture a new face photo if your expression changes
- The timeline in the sidebar tracks emotion changes across turns

## Features

| Feature | Description |
|---------|-------------|
| 📷 Webcam Capture | `st.camera_input` for reliable face capture |
| 📊 Emotion Bar Charts | Plotly charts showing all 7 emotion probabilities |
| 🔗 Fusion Panel | Fused emotion + mismatch detection + congruence score |
| 🤖 Adaptive Questions | LLM-generated follow-ups based on emotional state |
| 📈 Emotion Timeline | Sidebar chart tracking emotion changes over conversation |
| ⚙️ Configurable Fusion | Switch between simple/learned strategies, adjust weights |
| 🗑️ Session Reset | Clear chat, timeline, and start fresh |

## Sidebar Controls

- **Model Status**: Check if all 4 models loaded correctly
- **Fusion Strategy**: Switch between `simple` (rule-based) and `learned` (MLP)
- **Visual Weight**: Adjust visual vs. text weighting (simple mode only)
- **Emotion Timeline**: Live chart of fused emotions across conversation turns
- **Reset Session**: Clear everything and start over

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Visual CNN ❌ | Run `python emotions.py --mode train` to create `model.weights.h5` |
| LLM ❌ | Start Ollama: `ollama serve`. Pull model: `ollama pull llama3.1:8b` |
| No face detected | Move closer to camera, ensure good lighting, face forward |
| Slow text analysis | First run downloads ~250MB BERT models. Subsequent runs are instant |
| Slow question generation | Normal on CPU. M4 Mac should handle llama3.1:8b in ~2s |

## Deployment

### Streamlit Cloud
1. Push code to GitHub
2. Connect repo at [share.streamlit.io](https://share.streamlit.io)
3. Add `packages.txt` for OpenCV system deps:
   ```
   libgl1
   libglib2.0-0
   ```
4. Note: Ollama won't work on Streamlit Cloud (no local LLM). Use API fallback or deploy on a VPS.

### Hugging Face Spaces
1. Create a Space with Streamlit SDK
2. Upload files
3. Same Ollama limitation applies

### Local Demo (Recommended for Exam)
Run locally on your M4 MacBook. Zero network dependency after first setup.

## Exam Demo Script (5 minutes)

1. **Open app** → Show model status panel (all ✅)
2. **Make sad face + capture** → Show visual emotion chart (sadness high)
3. **Type "I'm fine"** → Show text analysis (neutral/positive)
4. **Point to fusion panel** → MISMATCH badge appears, congruence low
5. **Generate question** → LLM asks empathetic follow-up
6. **Show timeline** → Emotion changes tracked in sidebar
7. **Repeat with happy face + positive text** → ALIGNED badge, different question tone

## Files

| File | Description |
|------|-------------|
| `app.py` | Main Streamlit application |
| `requirements.txt` | All Python dependencies |
| `README_app.md` | This documentation |
