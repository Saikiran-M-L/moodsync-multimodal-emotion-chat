# MoodSyncAI — Multimodal emotion detection

Facial emotion recognition (FER-style CNN) extended with **text understanding**, **multimodal fusion**, and an **LLM-driven** conversational layer.

## Introduction

**MoodSyncAI** extends classical facial emotion recognition into a **multimodal** system: it combines what the camera sees with what the user types, then reasons about **agreement or mismatch** between expression and language.

At its core, a **convolutional neural network** classifies each detected face into **seven emotions** (angry, disgusted, fearful, happy, neutral, sad, surprised), aligned with the **FER-2013** benchmark (48×48 grayscale faces, from the ICML representation-learning challenge literature). A **Haar cascade** locates faces in frames before they are resized and fed to the network.

On top of that visual path, the project adds a **text analysis pipeline** (transformer-based emotion and sentiment), a **fusion layer** that blends visual and textual signals and flags incongruence (for example, a sad-looking face with strongly positive words), and a **generative question engine** (local LLM via **Ollama**) that proposes empathetic follow-up questions from the fused state and chat history.

You can run the full experience either as a **Streamlit** app or as a **React** front end with a **FastAPI** backend; both paths share the same Python models and fusion logic. See **Running MoodSyncAI** below and the topic-specific README files in this folder.

## What’s in this repository

| Area | Role |
|------|------|
| `src/app.py` | **Streamlit** MoodSync UI (camera, chat, fusion panels, charts). |
| `src/api.py` | **FastAPI** service for the React app (`/api/health`, `/api/status`, `/api/visual`, `/api/respond`). |
| `src/visual_emotion_cnn.py` | CNN inference wrapper used by Streamlit and the API. |
| `src/text_analysis_pipeline.py` | Hugging Face models for text emotion + sentiment. |
| `src/fusion_layer.py` | Simple (weighted) or learned (MLP) fusion + mismatch signals. |
| `src/generative_question_engine.py` | Ollama-backed questions + conversation helpers. |
| `src/emotions.py` | Train or run live **OpenCV** demo with the CNN (`--mode train` / `display`). |
| `moodsync-react/` | **Vite + React** client; see `moodsync-react/README.md`. |
| Topic guides | `README_app.md`, `README_visual_pipeline.md`, `README_fusion_layer.md`, `README_generative_engine.md` |

## Dependencies

- **Python 3** with pip.
- Core stack (see `requirements.txt`): **TensorFlow / Keras** (CNN), **OpenCV**, **PyTorch**, **Transformers**, **FastAPI**, **Uvicorn**, **Ollama** Python client, etc.
- **Streamlit** and **Plotly** are required for `src/app.py` but are not pinned in `requirements.txt`; install them if you use the Streamlit UI:

```bash
pip install streamlit plotly
```

- **Node.js** (for example 18+) and npm for `moodsync-react/`.
- **Ollama** running locally with a pulled chat model (for example `llama3.1:8b`) for generated questions—see `README_generative_engine.md`.

Install Python packages from the **repository root** (`Emotion-detection/`):

```bash
pip install -r requirements.txt
```

## Running MoodSyncAI

### Streamlit (all-in-one)

From the repository root:

```bash
streamlit run src/app.py
```

Or from `src/` (equivalent; matches `README_app.md`):

```bash
cd src
streamlit run app.py
```

Details, model checks, and troubleshooting: **`README_app.md`**.

### React + FastAPI

Terminal 1 (from repository root):

```bash
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

Terminal 2:

```bash
cd moodsync-react
npm install
npm run dev
```

Open the URL printed by Vite (typically `http://localhost:5173`). Optional: `VITE_API_BASE_URL` if the API is not on port 8000—see `moodsync-react/README.md`.

## Training the CNN (FER-2013)

1. **Dataset** — Prepare `src/data/train/` and `src/data/test/` with one subfolder per emotion (names must match what `emotions.py` expects; see that file and `README_visual_pipeline.md`). You can use Kaggle’s FER2013 export and helpers such as `src/dataset_prepare.py`, or try the automated download:

```bash
cd src
python download_dataset.py
```

This script uses the **Kaggle API** (`pip install --upgrade kaggle`). Authenticate with `~/.kaggle/kaggle.json` or set `KAGGLE_API_TOKEN` as described in `download_dataset.py`.

2. **Train**

```bash
cd src
python emotions.py --mode train
```

This produces `src/model.weights.h5` and saves accuracy/loss curves to `src/plot.png`.

3. **Optional: pretrained weights** — If you skip training, you can still place compatible weights at `src/model.weights.h5` (for example from an external archive linked in older forks of this project).

4. **Legacy webcam demo only** (CNN + OpenCV, no Streamlit):

```bash
cd src
python emotions.py --mode display
```

The reference implementation uses a compact CNN; reported validation performance in the original baseline is on the order of **~63%** on FER-style splits (your numbers may differ with data layout and epochs).

## Project layout (essential)

- **`src/data/`** — `train/` and `test/` image folders when training.
- **`src/model.weights.h5`** — CNN weights (created by training or copied in).
- **`src/haarcascade_frontalface_default.xml`** — Face detector cascade.
- **`src/emotions.py`**, **`src/download_dataset.py`**, **`src/dataset_prepare.py`** — Training and data utilities.

## Multimodal pipeline (high level)

1. **Face** → Haar detect → crop → 48×48 → CNN → seven-class softmax.
2. **User text** → transformer pipelines → emotion scores + sentiment.
3. **Fusion** → weighted blend (and/or learned MLP) → fused label, congruence, mismatch flag, short context string for the LLM.
4. **Generator** → Ollama produces opening or follow-up questions using fusion output and chat history.

For details, read **`README_fusion_layer.md`** and **`README_generative_engine.md`**.

## Data preparation (optional)

The [FER2013 dataset on Kaggle](https://www.kaggle.com/deadskull7/fer2013) is often distributed as a single CSV; this project expects **folder-based** train/test images for `emotions.py`. Use `dataset_prepare.py` as a reference if you convert CSV layouts or experiment with other datasets.

## References

* I. Goodfellow et al., “Challenges in Representation Learning: A report on three machine learning contests,” ICML / arXiv, 2013 (FER challenge context).
