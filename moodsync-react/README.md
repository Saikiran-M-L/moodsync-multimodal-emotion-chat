# MoodSyncAI React Demo

Interactive React frontend for the MoodSyncAI final project.

## Run

Start the Python API first:

```bash
cd ..
pip install -r requirements.txt
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

Then start React:

```bash
cd moodsync-react
npm install
npm run dev
```

Open `http://localhost:5173/`.

By default React calls `http://localhost:8000`. To use a different backend URL:

```bash
VITE_API_BASE_URL=http://localhost:8001 npm run dev
```

## What It Shows

- Webcam or demo capture for the visual emotion stage.
- Seven-class emotion distributions for visual, text, and fused outputs.
- Real Python model calls through FastAPI endpoints when the backend is running.
- Text sentiment and emotion analysis using HuggingFace models.
- Weighted multimodal fusion with mismatch detection.
- Adaptive follow-up questions using the Python generative engine.
- Session timeline, reset, fusion strategy toggle, and visual/text weighting.

## Demo Flow

1. Choose a demo visual signal such as `Sad`.
2. Click `Demo Capture`.
3. Use the positive quick reply: `I am fine, everything is great and I feel happy today.`
4. The dashboard flags a visual-negative/text-positive mismatch and generates a gentle probe.

If the Python backend is unavailable, the browser falls back to demo heuristics so the UI still works during presentation setup.
