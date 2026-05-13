"""
MoodSyncAI - Full Streamlit Application
========================================
Complete multimodal emotion-aware chat buddy.

Flow:
  1. User captures face via camera
  2. Visual emotion detected → opening question generated immediately
  3. User types reply → text analyzed → fused with visual → next question generated
  4. Repeat

Run with:
  streamlit run app.py

Author: MoodSyncAI Project
"""

import streamlit as st
import numpy as np
import cv2
import plotly.graph_objects as go
from datetime import datetime
from pathlib import Path
from typing import Any, Tuple

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MoodSyncAI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .mismatch-badge {
        background: linear-gradient(135deg, #ff6b6b, #ee5a5a);
        color: white;
        padding: 0.5rem 1.2rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 1rem;
        display: inline-block;
        margin: 0.5rem 0;
        box-shadow: 0 2px 8px rgba(255,107,107,0.3);
    }
    .aligned-badge {
        background: linear-gradient(135deg, #51cf66, #40c057);
        color: white;
        padding: 0.5rem 1.2rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 1rem;
        display: inline-block;
        margin: 0.5rem 0;
        box-shadow: 0 2px 8px rgba(81,207,102,0.3);
    }
    .question-box {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        font-size: 1.15rem;
        font-weight: 500;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(102,126,234,0.3);
    }
    .opening-box {
        background: linear-gradient(135deg, #11998e, #38ef7d);
        color: white;
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        font-size: 1.15rem;
        font-weight: 500;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(17,153,142,0.3);
    }
    .chat-user {
        background: #e3f2fd;
        padding: 0.8rem 1rem;
        border-radius: 12px 12px 12px 2px;
        margin: 0.3rem 0;
        max-width: 80%;
    }
    .chat-assistant {
        background: #f3e5f5;
        padding: 0.8rem 1rem;
        border-radius: 12px 12px 2px 12px;
        margin: 0.3rem 0;
        max-width: 80%;
        margin-left: auto;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        border-left: 4px solid #1f77b4;
    }
    .stProgress > div > div > div > div {
        background-color: #1f77b4;
    }
    .camera-hint {
        background: #fff3e0;
        border: 2px dashed #ff9800;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        color: #e65100;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def init_session_state():
    defaults = {
        "chat_history": [],
        "emotion_timeline": [],
        "current_visual_result": None,
        "current_text_result": None,
        "current_fusion_result": None,
        "current_question": None,
        "session_started": False,
        "turn_count": 0,
        "fusion_strategy": "simple",
        "camera_key": 0,
        "waiting_for_reply": False,
        "last_processed_image": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session_state()

# ---------------------------------------------------------------------------
# Lazy Module Loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_visual_model():
    try:
        from visual_emotion_cnn import VisualEmotionCNN
        cnn = VisualEmotionCNN(weights_path="model.weights.h5")
        return cnn, True
    except Exception as e:
        return None, False

@st.cache_resource(show_spinner=False)
def load_text_pipeline():
    try:
        from text_analysis_pipeline import TextAnalysisPipeline
        pipe = TextAnalysisPipeline(device="cpu", use_pipeline_api=True)
        return pipe, True
    except Exception as e:
        return None, False

@st.cache_resource(show_spinner=False)
def load_fusion_layer(strategy="simple"):
    try:
        from fusion_layer import FusionLayer
        layer = FusionLayer(strategy=strategy)
        return layer, True
    except Exception as e:
        return None, False

@st.cache_resource(show_spinner=False)
def load_generative_engine():
    try:
        from generative_question_engine import GenerativeQuestionEngine, ConversationManager
        engine = GenerativeQuestionEngine(model="llama3.1:8b", max_tokens=50)
        return engine, True
    except Exception as e:
        return None, False

cnn, cnn_ok = load_visual_model()
text_pipe, text_ok = load_text_pipeline()
fusion_layer, fusion_ok = load_fusion_layer(st.session_state.fusion_strategy)
gen_engine, gen_ok = load_generative_engine()

# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def emotion_label_and_mismatch_from_state(emotion_state: dict[str, Any]) -> Tuple[str, bool]:
    """Normalize fused_emotion / mismatch shapes from FusionResult.to_dict() vs simple turns."""
    fe = emotion_state.get("fused_emotion")
    if isinstance(fe, dict):
        label = str(fe.get("label", "unknown"))
    elif isinstance(fe, str):
        label = fe
    else:
        label = str(emotion_state.get("emotion", "unknown"))

    mm = emotion_state.get("mismatch")
    if isinstance(mm, dict):
        mismatch = bool(mm.get("detected", False))
    else:
        mismatch = bool(mm)

    return label, mismatch


def process_camera_image(camera_image) -> np.ndarray:
    """Convert Streamlit camera input to OpenCV BGR frame."""
    file_bytes = np.asarray(bytearray(camera_image.read()), dtype=np.uint8)
    frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    return frame

def get_emotion_color(emotion: str) -> str:
    colors = {
        "anger": "#e74c3c", "disgust": "#8e44ad", "fear": "#f39c12",
        "joy": "#f1c40f", "neutral": "#95a5a6", "sadness": "#3498db", "surprise": "#2ecc71",
        "Angry": "#e74c3c", "Disgusted": "#8e44ad", "Fearful": "#f39c12",
        "Happy": "#f1c40f", "Neutral": "#95a5a6", "Sad": "#3498db", "Surprised": "#2ecc71"
    }
    return colors.get(emotion, "#1f77b4")

def create_emotion_bar_chart(scores: dict, title: str):
    """Create a Plotly bar chart for emotion scores."""
    emotions = list(scores.keys())
    values = list(scores.values())
    colors = [get_emotion_color(e) for e in emotions]

    fig = go.Figure(data=[
        go.Bar(
            x=emotions,
            y=values,
            marker_color=colors,
            text=[f"{v:.1%}" for v in values],
            textposition="outside",
            textfont=dict(size=11)
        )
    ])
    fig.update_layout(
        title=title,
        yaxis=dict(range=[0, 1], tickformat=".0%", title="Confidence"),
        xaxis_title="Emotion",
        height=280,
        margin=dict(l=40, r=40, t=50, b=40),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    return fig

def create_timeline_chart(timeline_data: list):
    """Create emotion timeline chart."""
    if not timeline_data:
        return go.Figure()

    emotions = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
    turn_nums = list(range(1, len(timeline_data) + 1))

    fig = go.Figure()
    for emo in emotions:
        values = [t.get("scores", {}).get(emo, 0) for t in timeline_data]
        fig.add_trace(go.Scatter(
            x=turn_nums,
            y=values,
            mode="lines+markers",
            name=emo.capitalize(),
            line=dict(color=get_emotion_color(emo), width=2),
            marker=dict(size=6)
        ))

    fig.update_layout(
        title="Emotion Timeline",
        xaxis_title="Turn",
        yaxis=dict(range=[0, 1], tickformat=".0%", title="Confidence"),
        height=300,
        legend=dict(orientation="h", yanchor="bottom", y=-0.3),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    return fig

def add_to_timeline(fusion_result, turn_num: int):
    """Add fusion result to emotion timeline."""
    st.session_state.emotion_timeline.append({
        "turn": turn_num,
        "fused_emotion": fusion_result.fused_emotion_label,
        "scores": fusion_result.fused_emotion_scores,
        "mismatch": fusion_result.mismatch_detected,
        "congruence": fusion_result.congruence_score
    })

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<div class='main-header'>🧠 MoodSyncAI</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Multimodal Emotion-Aware Chat Buddy</div>", unsafe_allow_html=True)

    st.divider()

    # Model Status
    st.subheader("🔌 Model Status")
    status_cols = st.columns(2)
    with status_cols[0]:
        st.metric("Visual CNN", "✅" if cnn_ok else "❌")
        st.metric("Fusion", "✅" if fusion_ok else "❌")
    with status_cols[1]:
        st.metric("Text BERT", "✅" if text_ok else "❌")
        st.metric("LLM (Ollama)", "✅" if gen_ok else "❌")

    if not all([cnn_ok, text_ok, fusion_ok, gen_ok]):
        st.warning("Some models failed to load. Check terminal for errors.")

    st.divider()

    # Settings
    st.subheader("⚙️ Settings")

    strategy = st.radio(
        "Fusion Strategy",
        ["simple", "learned"],
        index=0 if st.session_state.fusion_strategy == "simple" else 1,
        help="Simple = rule-based. Learned = neural network."
    )
    if strategy != st.session_state.fusion_strategy:
        st.session_state.fusion_strategy = strategy
        st.cache_resource.clear()
        st.rerun()

    if strategy == "simple":
        v_weight = st.slider("Visual Weight", 0.0, 1.0, 0.55, 0.05)
        t_weight = 1.0 - v_weight
        st.caption(f"Text Weight: {t_weight:.2f}")

    st.divider()

    # Emotion Timeline
    st.subheader("📈 Emotion Timeline")
    if st.session_state.emotion_timeline:
        timeline_fig = create_timeline_chart(st.session_state.emotion_timeline)
        st.plotly_chart(timeline_fig, use_container_width=True, key="timeline_sidebar")
    else:
        st.info("Timeline appears after first interaction.")

    st.divider()
    st.caption(f"Turns: {st.session_state.turn_count}")
    st.caption(f"Session: {datetime.now().strftime('%H:%M:%S')}")

    if st.button("🗑️ Reset Session", use_container_width=True):
        for key in ["chat_history", "emotion_timeline", "current_visual_result",
                    "current_text_result", "current_fusion_result", "current_question",
                    "session_started", "turn_count", "waiting_for_reply", "last_processed_image"]:
            st.session_state[key] = [] if "history" in key or "timeline" in key else None
        st.session_state["session_started"] = False
        st.session_state["turn_count"] = 0
        st.session_state["waiting_for_reply"] = False
        st.session_state["camera_key"] = st.session_state.camera_key + 1
        st.rerun()

# ---------------------------------------------------------------------------
# Main Layout
# ---------------------------------------------------------------------------
st.markdown("<div class='main-header'>🧠 MoodSyncAI</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>Capture your face, and MoodSync will ask you a question based on how you feel.</div>", unsafe_allow_html=True)

# ── INSTRUCTION BANNER ──
if not st.session_state.session_started:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #667eea, #764ba2); color: white; padding: 1.2rem; border-radius: 12px; margin-bottom: 1rem;">
        <b>👋 Welcome!</b> Take a photo of your face using the camera below. MoodSync will detect your emotion and start the conversation.
    </div>
    """, unsafe_allow_html=True)

# Top Row: Visual + Chat
left_col, right_col = st.columns([1, 1])

# ── LEFT COLUMN: Visual Emotion ──
with left_col:
    st.subheader("📷 Visual Emotion")

    camera_image = st.camera_input(
        "Capture your face",
        key=f"camera_{st.session_state.camera_key}"
    )

    # ── AUTO-PROCESS CAMERA IMAGE ──
    if camera_image is not None and cnn_ok:
        # Check if this is a NEW image (not already processed)
        current_image_id = id(camera_image)

        if current_image_id != st.session_state.last_processed_image:
            # New capture! Process it.
            frame = process_camera_image(camera_image)
            v_result = cnn.predict_frame(frame)
            st.session_state.current_visual_result = v_result
            st.session_state.last_processed_image = current_image_id
            st.session_state.session_started = True

            # Show annotated frame
            if v_result.face_detected:
                annotated = cnn.draw_result_on_frame(frame, v_result, show_all_scores=True)
                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                st.image(annotated_rgb, use_container_width=True)

                # Emotion bar chart
                fig = create_emotion_bar_chart(
                    v_result.scores,
                    f"Detected: {v_result.emotion_label} ({v_result.confidence:.1%})"
                )
                st.plotly_chart(fig, use_container_width=True, key="visual_chart")

                # ── GENERATE OPENING QUESTION IMMEDIATELY ──
                if gen_ok and not st.session_state.waiting_for_reply:
                    with st.spinner("MoodSync is reading your emotions..."):
                        opening = gen_engine.generate_opening_question(v_result)
                        st.session_state.current_question = opening

                        # Add to chat history
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": opening.question,
                            "timestamp": datetime.now().isoformat(),
                            "emotion_state": {"visual_only": True, "emotion": v_result.emotion_label},
                            "is_opening": True
                        })

                        st.session_state.turn_count += 1
                        st.session_state.waiting_for_reply = True

                        # Add to timeline
                        st.session_state.emotion_timeline.append({
                            "turn": st.session_state.turn_count,
                            "fused_emotion": v_result.emotion_label,
                            "scores": {k.lower(): v for k, v in v_result.scores.items()},
                            "mismatch": False,
                            "congruence": 1.0,
                            "visual_only": True
                        })

                        st.rerun()
            else:
                st.warning("⚠️ No face detected. Please position your face clearly in the camera and try again.")
                st.session_state.session_started = False

    elif not cnn_ok:
        st.error("❌ Visual CNN not loaded. Train first: `python emotions.py --mode train` to create `model.weights.h5`")
    else:
        st.markdown("<div class='camera-hint'>📸 Click the camera button above to take a photo of your face.<br>MoodSync will detect your emotion and start chatting!</div>", unsafe_allow_html=True)

# ── RIGHT COLUMN: Chat ──
with right_col:
    st.subheader("💬 Conversation")

    # Chat history display
    chat_container = st.container(height=400)
    with chat_container:
        if not st.session_state.chat_history:
            st.markdown("<div style='text-align:center; color:#999; padding-top:100px;'>Take a photo to start the conversation!</div>", unsafe_allow_html=True)

        for i, turn in enumerate(st.session_state.chat_history):
            if turn["role"] == "user":
                st.markdown(f"<div class='chat-user'><b>You:</b> {turn['content']}</div>", unsafe_allow_html=True)
            else:
                # Check if this is an opening question
                is_opening = turn.get("is_opening", False)
                box_class = "opening-box" if is_opening else "chat-assistant"
                prefix = "🌟 MoodSync (opening)" if is_opening else "🤖 MoodSync"

                st.markdown(f"<div class='{box_class}'><b>{prefix}:</b> {turn['content']}</div>", unsafe_allow_html=True)

                if turn.get("emotion_state"):
                    emo, mis = emotion_label_and_mismatch_from_state(turn["emotion_state"])
                    badge = "🔴 MISMATCH" if mis else "🟢 ALIGNED"
                    st.caption(f"_{emo.capitalize()} | {badge}_")

    # ── TEXT INPUT (only after session started) ──
    if st.session_state.session_started:
        user_input = st.chat_input("Type your reply...", key="chat_input")

        if user_input and text_ok:
            # Analyze text
            t_result = text_pipe.analyze(user_input)
            st.session_state.current_text_result = t_result

            # Add user turn
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_input,
                "timestamp": datetime.now().isoformat()
            })

            # ── RUN FUSION ──
            if st.session_state.current_visual_result and fusion_ok:
                if st.session_state.fusion_strategy == "simple":
                    from fusion_layer import SimpleFusion
                    simple_fusion = SimpleFusion(visual_weight=0.55, text_weight=0.45)
                    f_result = simple_fusion.fuse(
                        visual_scores=st.session_state.current_visual_result.scores,
                        text_emotion_scores=t_result.emotion_scores,
                        text_sentiment_label=t_result.sentiment_label,
                        text_sentiment_confidence=t_result.sentiment_confidence
                    )
                else:
                    f_result = fusion_layer.fuse(
                        st.session_state.current_visual_result,
                        t_result
                    )

                st.session_state.current_fusion_result = f_result

                # ── GENERATE NEXT QUESTION ──
                if gen_ok:
                    from generative_question_engine import ChatTurn
                    convo_history = []
                    for turn in st.session_state.chat_history:
                        convo_history.append(ChatTurn(
                            timestamp=turn.get("timestamp", ""),
                            role=turn["role"],
                            content=turn["content"],
                            emotion_state=turn.get("emotion_state")
                        ))

                    with st.spinner("MoodSync is thinking..."):
                        q_result = gen_engine.generate_question(
                            fused_result=f_result,
                            conversation_history=convo_history,
                            user_text=user_input
                        )
                        st.session_state.current_question = q_result

                        # Add assistant turn
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": q_result.question,
                            "timestamp": datetime.now().isoformat(),
                            "emotion_state": f_result.to_dict()
                        })

                        st.session_state.turn_count += 1

                        # Add to timeline
                        add_to_timeline(f_result, st.session_state.turn_count)

                st.rerun()
    else:
        st.info("📷 Take a photo first to start the conversation.")

# ---------------------------------------------------------------------------
# Middle Section: Analysis Dashboard (shown after text input)
# ---------------------------------------------------------------------------
if st.session_state.current_text_result is not None:
    st.divider()
    st.subheader("📊 Analysis Dashboard")

    # Three columns: Visual | Text | Fusion
    dash_col1, dash_col2, dash_col3 = st.columns(3)

    with dash_col1:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.markdown("**👁️ Visual Emotion**")
        if st.session_state.current_visual_result:
            v = st.session_state.current_visual_result
            st.markdown(f"<h3 style='margin:0;'>{v.emotion_label}</h3>", unsafe_allow_html=True)
            st.progress(v.confidence)
            st.caption(f"Confidence: {v.confidence:.1%}")

            fig = create_emotion_bar_chart(v.scores, "Visual Scores")
            st.plotly_chart(fig, use_container_width=True, key="dash_visual")
        st.markdown("</div>", unsafe_allow_html=True)

    with dash_col2:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.markdown("**💬 Text Analysis**")
        t = st.session_state.current_text_result
        st.markdown(f"<h4 style='margin:0;'>Emotion: {t.emotion_label}</h4>", unsafe_allow_html=True)
        st.progress(t.emotion_confidence)
        st.caption(f"Confidence: {t.emotion_confidence:.1%}")
        st.markdown(f"<h4 style='margin:0;'>Sentiment: {t.sentiment_label}</h4>", unsafe_allow_html=True)
        st.progress(t.sentiment_confidence)
        st.caption(f"Confidence: {t.sentiment_confidence:.1%}")

        fig = create_emotion_bar_chart(t.emotion_scores, "Text Emotion Scores")
        st.plotly_chart(fig, use_container_width=True, key="dash_text")
        st.markdown("</div>", unsafe_allow_html=True)

    with dash_col3:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.markdown("**🔗 Fusion Result**")
        if st.session_state.current_fusion_result:
            f = st.session_state.current_fusion_result
            st.markdown(f"<h3 style='margin:0;'>{f.fused_emotion_label.capitalize()}</h3>", unsafe_allow_html=True)
            st.progress(f.fused_emotion_confidence)
            st.caption(f"Confidence: {f.fused_emotion_confidence:.1%}")

            if f.mismatch_detected:
                st.markdown(f"<div class='mismatch-badge'>⚠️ MISMATCH</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='aligned-badge'>✅ ALIGNED</div>", unsafe_allow_html=True)

            st.caption(f"Congruence: {f.congruence_score:.2f}")
            st.caption(f"Mismatch confidence: {f.mismatch_confidence:.1%}")

            fig = create_emotion_bar_chart(f.fused_emotion_scores, "Fused Scores")
            st.plotly_chart(fig, use_container_width=True, key="dash_fused")
        st.markdown("</div>", unsafe_allow_html=True)

    # Context summary
    if st.session_state.current_fusion_result:
        with st.expander("📝 LLM Context Summary"):
            st.write(st.session_state.current_fusion_result.context_summary)
            st.json(st.session_state.current_fusion_result.to_dict())

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption("MoodSyncAI | DA3 Deep Learning & GenAI Final Project | Built with Streamlit + PyTorch + Transformers + Ollama")
