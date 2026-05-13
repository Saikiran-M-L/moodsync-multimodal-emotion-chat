# Generative Question Engine

## Overview
Adaptive follow-up question generator powered by **llama3.1:8b** via Ollama.
Takes fused emotional state and conversation history, outputs empathetic,
context-aware questions.

## Prerequisites

```bash
# 1. Install Ollama (https://ollama.com)
# 2. Pull the model
ollama pull llama3.1:8b

# 3. Start Ollama server
ollama serve

# 4. Install Python client
pip install ollama
```

## Usage

### Basic: Generate Follow-Up Question

```python
from generative_question_engine import GenerativeQuestionEngine
from fusion_layer import FusionLayer

# Initialize
engine = GenerativeQuestionEngine(model="llama3.1:8b")

# After fusion
fusion_result = fusion_layer.fuse(visual_result, text_result)

# Generate question
result = engine.generate_question(
    fused_result=fusion_result,
    conversation_history=chat_history,  # List of ChatTurn objects
    user_text=user_reply
)

print(result.question)
# "Your words sound okay, but your expression seems heavier. What feels hardest to say plainly?"
```

### Opening Question (Visual-Only)

```python
# Before any text input — based on first webcam capture
opening = engine.generate_opening_question(visual_result)
print(opening.question)
# "You seem a bit weighed down. What has felt heavy lately?"
```

### Conversation Manager (Session State)

```python
from generative_question_engine import ConversationManager

convo = ConversationManager()
convo.add_turn("assistant", "How are you today?")
convo.add_turn("user", "I'm fine.", emotion_state={"fused": "neutral"})

history = convo.get_history()
convo.save("session.json")
```

## Question Strategies

The engine automatically selects a strategy based on fused state:

| Condition | Strategy | Example Output |
|-----------|----------|----------------|
| Mismatch > 70% | `strong_mismatch_probe` | *"Your words sound okay, but your expression seems heavier. What feels hardest to say plainly?"* |
| Mismatch 40–70% | `possible_mismatch_clarify` | *"How close does that answer feel to what is actually going on inside?"* |
| Fused = anger/fear/sadness | `distress_support` | *"What do you wish someone understood about this feeling?"* |
| Fused = joy | `positive_reinforcement` | *"What part of this good feeling do you want to hold onto?"* |
| Fused = neutral | `exploratory_neutral` | *"What has been taking most of your attention today?"* |

## Output Structure

```python
QuestionResult(
    question="Your words sound okay, but your expression seems heavier. What feels hardest to say plainly?",
    reasoning="Generated based on strong_mismatch_probe with congruence=0.25",
    strategy_used="strong_mismatch_probe",
    raw_llm_output="Your words sound okay, but your expression seems heavier. What feels hardest to say plainly?"
)
```

## Fallback Safety

If Ollama is unreachable or returns invalid output, the engine falls back to strategy-specific questions based on emotional state. It avoids repeating recent assistant questions, so your demo keeps moving naturally.

## Configuration

```python
engine = GenerativeQuestionEngine(
    model="llama3.1:8b",      # Ollama model name
    temperature=0.7,           # 0.0 = rigid, 1.0 = creative
    max_tokens=50,             # Keep questions short
    context_window=10,         # How many past turns to include
    system_prompt="Custom persona..."  # Override default
)
```

## Files

| File | Description |
|------|-------------|
| `generative_question_engine.py` | Main module with engine + conversation manager |
| `requirements_generative.txt` | Dependencies |
| `README_generative_engine.md` | This file |
