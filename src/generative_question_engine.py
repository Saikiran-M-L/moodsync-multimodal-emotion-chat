"""
MoodSyncAI - Generative Question Engine
========================================
Produces adaptive, empathetic follow-up questions based on fused multimodal
emotional state using a locally hosted LLM (Ollama + llama3.1:8b).

Integrates with:
  - FusionLayer output (fused emotion, mismatch flag, context summary)
  - Conversation history for coherent multi-turn dialogue

Author: MoodSyncAI Project
"""

import json
import re
import hashlib
from typing import List, Dict, Optional, Literal
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

try:
    import ollama
except ImportError:
    ollama = None


def _get_ollama_client():
    """Return the Ollama package, retrying import if it was installed after startup."""
    global ollama
    if ollama is None:
        try:
            import ollama as ollama_package
            ollama = ollama_package
        except ImportError:
            return None
    return ollama


EMOTION_ALIASES = {
    "angry": "anger",
    "anger": "anger",
    "disgusted": "disgust",
    "disgust": "disgust",
    "fearful": "fear",
    "fear": "fear",
    "happy": "joy",
    "joy": "joy",
    "neutral": "neutral",
    "sad": "sadness",
    "sadness": "sadness",
    "surprised": "surprise",
    "surprise": "surprise",
    "none": "neutral",
    "unknown": "neutral",
}


STRATEGY_PROFILES = {
    "strong_mismatch_probe": {
        "goal": (
            "The face/text signals strongly disagree. Gently name the gap without sounding accusatory. "
            "Invite the user to clarify what feels safer to say."
        ),
        "tone": "soft, indirect, permission-giving",
        "avoid": "Do not say you are lying, masking, hiding, or pretending.",
        "examples": [
            "Part of you sounds okay, but another part seems heavy. What feels unsaid?",
            "Your words say one thing, and your expression suggests another. What should I listen to most?",
        ],
    },
    "possible_mismatch_clarify": {
        "goal": (
            "Signals are mixed but uncertain. Ask a non-leading clarification question that lets the user correct you."
        ),
        "tone": "curious, tentative, non-judgmental",
        "avoid": "Do not overstate confidence or force an emotional label.",
        "examples": [
            "I might be reading this wrong, but what part of that feels complicated?",
            "How close does that answer feel to what is actually going on inside?",
        ],
    },
    "distress_support": {
        "goal": (
            "The fused emotion suggests distress. Ask about the experience, need, or pressure behind the feeling."
        ),
        "tone": "grounded, warm, validating",
        "avoid": "Do not give advice, diagnose, or tell them to calm down.",
        "examples": [
            "What has been the hardest part of carrying this today?",
            "What do you wish someone understood about this feeling?",
        ],
    },
    "positive_reinforcement": {
        "goal": (
            "The user seems genuinely positive. Help them savor or explain the good moment."
        ),
        "tone": "bright but not exaggerated",
        "avoid": "Do not make the question sound fake or overly excited.",
        "examples": [
            "What part of this good feeling do you want to hold onto?",
            "What made this moment feel especially good for you?",
        ],
    },
    "exploratory_neutral": {
        "goal": (
            "The user seems neutral or low-signal. Ask a simple reflection question that opens space."
        ),
        "tone": "calm, spacious, easy to answer",
        "avoid": "Do not imply something is wrong.",
        "examples": [
            "What has been taking most of your attention today?",
            "If your mood had a headline right now, what would it be?",
        ],
    },
    "general_checkin": {
        "goal": (
            "Signals are unclear. Ask one open question that helps the user choose the direction."
        ),
        "tone": "simple, human, conversational",
        "avoid": "Do not use generic therapy cliches.",
        "examples": [
            "Where would you like to begin with what you are feeling?",
            "What feels most important to name first?",
        ],
    },
}


FALLBACK_QUESTIONS = {
    "strong_mismatch_probe": [
        "Your words sound okay, but your expression seems heavier. What feels hardest to say plainly?",
        "Part of you says things are fine, but another part seems tense. What is underneath that?",
        "I notice a gap between your words and expression. Which part should we pay attention to?",
    ],
    "possible_mismatch_clarify": [
        "I might be reading this wrong, but what part of that feels complicated?",
        "How close does that answer feel to what is actually going on inside?",
        "What would make your words and your feeling line up more clearly?",
    ],
    "distress_support": [
        "What has been the hardest part of carrying this today?",
        "What do you wish someone understood about this feeling?",
        "What feels most urgent for you to get off your chest?",
    ],
    "positive_reinforcement": [
        "What part of this good feeling do you want to hold onto?",
        "What made this moment feel especially good for you?",
        "Who or what helped create this brighter feeling?",
    ],
    "exploratory_neutral": [
        "What has been taking most of your attention today?",
        "If your mood had a headline right now, what would it be?",
        "What is one small thing you have noticed about yourself today?",
    ],
    "general_checkin": [
        "Where would you like to begin with what you are feeling?",
        "What feels most important to name first?",
        "What would feel useful to explore for a minute?",
    ],
}


# Fixed openings: used as Ollama tone anchors and as fallback if the LLM fails.
OPENING_ANCHOR_PROMPTS = {
    "sadness": "You seem a bit weighed down. What has felt heavy lately?",
    "anger": "You look tense, like something is pressing on you. What feels unfair right now?",
    "fear": "You seem a little uneasy. What is your mind trying to prepare for?",
    "joy": "You seem brighter right now. What is giving you that lift today?",
    "surprise": "You look caught by something. What changed or stood out to you?",
    "disgust": "Something seems uncomfortable or off. What has been bothering you today?",
    "neutral": "You seem fairly steady. What is your mind resting on at the moment?",
}
DEFAULT_OPENING_ANCHOR = "What feels most present for you right now?"

# Injected into the opening prompt so joy vs surprise (and others) stay lexically distinct.
OPENING_EMOTION_GUIDES = {
    "joy": """EMOTION-SPECIFIC DIRECTION — **joy** (warmth / ease / uplift):
- Invite what feels **pleasant, light, or sustaining**—not a double-take or “something happened” curiosity.
- **Do not** use attention/surprise scaffolds: no “what caught your attention”, “what’s caught your attention”,
  “what caught your eye” + “attention”, or “in this moment” as empty filler.
- Vary openings: not every line should start with “What”; “Where”, “Who”, or “How” are fine when natural.
- Avoid surprise lexicon here (startled, shocked, sudden twist, plot twist).""",
    "surprise": """EMOTION-SPECIFIC DIRECTION — **surprise** (re-orienting / sudden salience):
- Invite a **shift, jolt, or unexpected detail**—not warmth, cheer, or “smile” framing.
- **Do not** reuse joy language: no smile, brighter, lift, happy, cheerful, good mood.
- **Do not** use the generic “what caught your attention” template (it reads identical to joy and feels robotic).
- Prefer angles like **what shifted**, **what landed suddenly**, **what you didn’t expect to notice**, **what rewired your focus**—different sentence shape from a joy opener.""",
    "sadness": """EMOTION-SPECIFIC DIRECTION — **sadness** (weight / depletion):
- Stay soft and spacious; avoid cheer-up or “look on the bright side.”
- Avoid generic attention hooks; keep the tone grounded.""",
    "anger": """EMOTION-SPECIFIC DIRECTION — **anger** (pressure / unfairness):
- Acknowledge tension without blaming; invite what feels pressed or unfair.
- Avoid cliché “what made you mad”; be specific to pressure or boundaries.""",
    "fear": """EMOTION-SPECIFIC DIRECTION — **fear** (unease / anticipation):
- Invite what feels uncertain or what their mind is bracing for—not alarmist language.""",
    "disgust": """EMOTION-SPECIFIC DIRECTION — **disgust** (aversion / “off” feeling):
- Stay respectful; invite what feels uncomfortable or misaligned without graphic detail.""",
    "neutral": """EMOTION-SPECIFIC DIRECTION — **neutral** (steady / low signal):
- Keep it open and low-pressure; avoid implying something is wrong or exciting.""",
    "_default": """EMOTION-SPECIFIC DIRECTION:
- Match the CNN label above; avoid generic attention-catcher templates and vary your first words.""",
}


@dataclass
class ChatTurn:
    """A single turn in the conversation."""
    timestamp: str
    role: Literal["system", "user", "assistant"]
    content: str
    emotion_state: Optional[Dict] = field(default=None)

    def to_dict(self) -> Dict:
        return {
            "timestamp": self.timestamp,
            "role": self.role,
            "content": self.content,
            "emotion_state": self.emotion_state
        }


@dataclass
class QuestionResult:
    """Output from the generative question engine."""
    question: str
    reasoning: str
    strategy_used: str
    raw_llm_output: str

    def __repr__(self) -> str:
        return f"QuestionResult(question='{self.question}', strategy='{self.strategy_used}')"


class GenerativeQuestionEngine:
    """
    Adaptive question generator powered by llama3.1:8b via Ollama.

    Takes fused emotional state and conversation history, then generates
    context-aware, empathetic follow-up questions.

    Usage:
        >>> engine = GenerativeQuestionEngine(model="llama3.1:8b")
        >>> result = engine.generate_question(fusion_result, conversation_history)
        >>> print(result.question)
        "You say you're fine, but I sense something's weighing on you. Want to talk about it?"
    """

    def __init__(
        self,
        model: str = "llama3.1:8b",
        temperature: float = 0.7,
        max_tokens: int = 50,
        context_window: int = 10,
        system_prompt: Optional[str] = None
    ):
        """
        Args:
            model: Ollama model name (must be pulled first: ollama pull llama3.1:8b)
            temperature: 0.0 = deterministic, 1.0 = creative
            max_tokens: Max output length (questions should be short)
            context_window: Number of recent turns to include in prompt
            system_prompt: Custom system persona (optional)
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.context_window = context_window

        # Default system persona
        self.system_prompt = system_prompt or (
            "You are MoodSync, an empathetic AI chat buddy. Your goal is to help users "
            "notice and express their feelings through gentle, thoughtful questions. "
            "You adapt to multimodal emotion signals without overclaiming certainty. "
            "You never diagnose, lecture, reassure automatically, or give advice. "
            "You ask exactly one question that feels specific to this moment."
        )

        # Verify Ollama is reachable
        self._verify_ollama()

    def _verify_ollama(self):
        """Check that Ollama is running and the model is available."""
        ollama_client = _get_ollama_client()
        if ollama_client is None:
            print("[!] Ollama Python package not installed. Fallback questions will be used.")
            return

        try:
            # Lightweight ping
            ollama_client.list()
            print(f"[GenerativeEngine] Ollama connected. Model: {self.model}")
        except Exception as e:
            print(f"[!] Ollama connection failed: {e}")
            print(f"[!] Make sure Ollama is running: ollama serve")
            print(f"[!] And the model is pulled: ollama pull {self.model}")

    def _build_prompt(
        self,
        fused_result,
        conversation_history: List[ChatTurn],
        user_text: str
    ) -> str:
        """
        Construct the prompt for the LLM.

        Args:
            fused_result: FusionResult from fusion_layer.py
            conversation_history: List of previous ChatTurn objects
            user_text: The user's latest text reply

        Returns:
            Formatted prompt string
        """
        # Extract key info from fusion
        fused_emo = self._normalize_emotion(fused_result.fused_emotion_label)
        fused_conf = fused_result.fused_emotion_confidence
        mismatch = fused_result.mismatch_detected
        mismatch_conf = fused_result.mismatch_confidence
        congruence = fused_result.congruence_score
        visual_emo = self._normalize_emotion(fused_result.visual_dominant)
        text_emo = self._normalize_emotion(fused_result.text_dominant)
        text_sent = fused_result.text_sentiment
        context = fused_result.context_summary

        # Build conversation context (last N turns)
        convo_text = self._format_conversation(conversation_history)
        last_questions = self._recent_assistant_questions(conversation_history)

        # Determine questioning strategy
        strategy_key = self._infer_strategy(fused_result)
        strategy = self._build_strategy_instructions(strategy_key)
        emotion_snapshot = self._emotion_snapshot(
            fused_emo=fused_emo,
            fused_conf=fused_conf,
            visual_emo=visual_emo,
            text_emo=text_emo,
            text_sent=text_sent,
            mismatch=mismatch,
            mismatch_conf=mismatch_conf,
            congruence=congruence,
            context=context,
        )

        prompt = f"""{self.system_prompt}

CURRENT EMOTIONAL STATE:
{emotion_snapshot}

{strategy}

CONVERSATION HISTORY:
{convo_text}

RECENT QUESTIONS TO AVOID REPEATING:
{last_questions}

USER'S LATEST MESSAGE: "{user_text}"

INSTRUCTIONS:
1. Generate exactly ONE follow-up question.
2. Keep it between 8 and 18 words.
3. Use the user's latest message when it gives you a concrete hook.
4. Prefer "what" or "how" questions; avoid yes/no questions unless mismatch is strong.
5. Do not repeat recent questions or use generic "Want to talk about it?"
6. Output ONLY the question, with no labels, quotes, bullets, or explanation.

YOUR QUESTION:"""

        return prompt

    @staticmethod
    def _normalize_emotion(label: str) -> str:
        """Normalize visual/text labels into the shared 7-class emotion space."""
        return EMOTION_ALIASES.get(str(label).strip().lower(), str(label).strip().lower())

    def _emotion_snapshot(
        self,
        fused_emo: str,
        fused_conf: float,
        visual_emo: str,
        text_emo: str,
        text_sent: str,
        mismatch: bool,
        mismatch_conf: float,
        congruence: float,
        context: str,
    ) -> str:
        """Format model outputs in a compact way that the LLM can reason from."""
        confidence_note = (
            "high confidence" if fused_conf >= 0.7
            else "moderate confidence" if fused_conf >= 0.45
            else "low confidence"
        )
        mismatch_note = (
            f"mismatch likely ({mismatch_conf:.1%})"
            if mismatch
            else f"signals mostly aligned ({congruence:.2f} congruence)"
        )
        return "\n".join([
            f"- Fused emotion: {fused_emo} ({fused_conf:.1%}, {confidence_note})",
            f"- Visual emotion: {visual_emo}",
            f"- Text emotion: {text_emo}",
            f"- Text sentiment: {text_sent}",
            f"- Signal relationship: {mismatch_note}",
            f"- Context summary: {context}",
        ])

    def _format_conversation(self, conversation_history: List[ChatTurn]) -> str:
        """Render recent conversation turns without timestamps or bulky metadata."""
        recent_turns = conversation_history[-self.context_window:]
        if not recent_turns:
            return "(Start of conversation)"

        rendered = []
        for turn in recent_turns:
            content = re.sub(r"\s+", " ", turn.content).strip()
            if len(content) > 180:
                content = content[:177].rstrip() + "..."
            rendered.append(f"{turn.role.upper()}: {content}")
        return "\n".join(rendered)

    def _recent_assistant_questions(self, conversation_history: List[ChatTurn]) -> str:
        """List recent assistant questions so the model avoids repeating them."""
        questions = [
            re.sub(r"\s+", " ", turn.content).strip()
            for turn in conversation_history
            if turn.role == "assistant" and "?" in turn.content
        ][-3:]
        return "\n".join(f"- {q}" for q in questions) if questions else "- None"

    def _build_strategy_instructions(self, strategy_key: str) -> str:
        """Build strategy guidance with examples for the selected emotional state."""
        profile = STRATEGY_PROFILES[strategy_key]
        examples = "\n".join(f"- {example}" for example in profile["examples"])
        return f"""STRATEGY: {strategy_key}
Goal: {profile["goal"]}
Tone: {profile["tone"]}
Avoid: {profile["avoid"]}
Good examples:
{examples}"""

    def generate_question(
        self,
        fused_result,
        conversation_history: List[ChatTurn],
        user_text: str,
        retry_on_empty: bool = True
    ) -> QuestionResult:
        """
        Generate an adaptive follow-up question.

        Args:
            fused_result: FusionResult from fusion_layer.py
            conversation_history: List of ChatTurn objects
            user_text: User's latest text input
            retry_on_empty: If True, retries once if LLM returns empty/invalid

        Returns:
            QuestionResult with the generated question
        """
        prompt = self._build_prompt(fused_result, conversation_history, user_text)
        strategy = self._infer_strategy(fused_result)

        try:
            ollama_client = _get_ollama_client()
            if ollama_client is None:
                raise RuntimeError("Ollama Python package is not installed")

            response = ollama_client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                    "num_ctx": 4096,
                    "stop": ["\n", "USER:", "ASSISTANT:", "SYSTEM:"]
                }
            )

            raw_output = response["message"]["content"].strip()

            # Clean up common LLM artifacts
            question = self._clean_output(raw_output)

            # Retry if empty or too short
            if retry_on_empty and not self._is_valid_question(question):
                response = ollama_client.chat(
                    model=self.model,
                    messages=[
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": question or "What feels most important to name first?"},
                        {"role": "user", "content": "Rewrite as exactly one natural question, 8 to 18 words, no explanation."}
                    ],
                    options={
                        "temperature": max(0.2, self.temperature - 0.2),
                        "num_predict": self.max_tokens,
                        "stop": ["\n"]
                    }
                )
                raw_output = response["message"]["content"].strip()
                question = self._clean_output(raw_output)

            if not self._is_valid_question(question):
                question = self._fallback_question(fused_result, conversation_history, user_text)

            return QuestionResult(
                question=question,
                reasoning=f"Generated based on {strategy} with congruence={fused_result.congruence_score:.2f}",
                strategy_used=strategy,
                raw_llm_output=raw_output
            )

        except Exception as e:
            # Fallback questions if Ollama fails
            fallback = self._fallback_question(fused_result, conversation_history, user_text)
            return QuestionResult(
                question=fallback,
                reasoning=f"Ollama error ({e}). Used fallback question for {strategy}.",
                strategy_used=strategy,
                raw_llm_output=""
            )

    def _clean_output(self, text: str) -> str:
        """Clean LLM output: remove quotes, explanations, etc."""
        text = re.sub(r"\s+", " ", text or "").strip()
        text = text.strip().strip('"').strip("'").strip()

        # Remove common prefixes and bullets.
        text = re.sub(
            r"^(?:[-*]\s*)?(?:question|q|follow-up|ask|moodsync|assistant)\s*:\s*",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()
        text = re.sub(r"^\d+[\).\s-]+", "", text).strip()

        # Keep the first complete question.
        match = re.search(r"([^?]*\?)", text)
        if match:
            text = match.group(1)

        text = text.strip().strip('"').strip("'").strip()
        if text and not text.endswith("?"):
            text = text.rstrip(".!,:;") + "?"
        return text

    def _is_valid_question(self, question: str) -> bool:
        """Validate that the generated text is one useful question."""
        if not question or not question.endswith("?"):
            return False
        if question.count("?") != 1:
            return False
        words = re.findall(r"\b[\w']+\b", question)
        if len(words) < 5 or len(words) > 24:
            return False
        lowered = question.lower()
        banned_phrases = [
            "as an ai",
            "i cannot",
            "here is",
            "the question",
            "diagnose",
            "you should",
        ]
        return not any(phrase in lowered for phrase in banned_phrases)

    @staticmethod
    def _opening_sounds_generic_attention(q: str) -> bool:
        """True if the model reused the joy/surprise-colliding 'attention' scaffold."""
        low = (q or "").lower()
        if "caught your attention" in low or "catch your attention" in low:
            return True
        if "what's caught" in low and "attention" in low:
            return True
        if "what caught" in low and "attention" in low:
            return True
        return False

    @staticmethod
    def _opening_emotion_lexicon_mismatch(q: str, emotion: str) -> bool:
        """True if wording reads like the wrong emotion (e.g. smile framing on surprise)."""
        low = (q or "").lower()
        if emotion == "surprise":
            if any(
                t in low
                for t in (
                    "smile",
                    "smiling",
                    "brighter",
                    "cheerful",
                    "joyful",
                    "good mood",
                    "brought a smile",
                    " giving you that lift",
                    "that lift today",
                )
            ):
                return True
        if emotion == "joy":
            if any(
                t in low
                for t in (
                    "startled",
                    "shocked",
                    "double-take",
                    "double take",
                    "plot twist",
                    "unexpected twist",
                )
            ):
                return True
        return False

    def _is_valid_opening_question(self, question: str, emotion: str) -> bool:
        """Opening-specific validation: shape + no generic scaffolds + emotion-consistent lexicon."""
        if not self._is_valid_question(question):
            return False
        if self._opening_sounds_generic_attention(question):
            return False
        if self._opening_emotion_lexicon_mismatch(question, emotion):
            return False
        return True

    def _infer_strategy(self, fused_result) -> str:
        """Infer which strategy was applied."""
        fused_emotion = self._normalize_emotion(fused_result.fused_emotion_label)
        if fused_result.mismatch_detected and fused_result.mismatch_confidence > 0.7:
            return "strong_mismatch_probe"
        elif fused_result.mismatch_detected:
            return "possible_mismatch_clarify"
        elif fused_emotion in {"anger", "fear", "sadness"}:
            return "distress_support"
        elif fused_emotion == "joy":
            return "positive_reinforcement"
        elif fused_emotion == "neutral":
            return "exploratory_neutral"
        else:
            return "general_checkin"

    def _fallback_question(
        self,
        fused_result,
        conversation_history: Optional[List[ChatTurn]] = None,
        user_text: str = "",
    ) -> str:
        """Deterministic, strategy-specific fallback if Ollama is unavailable."""
        strategy = self._infer_strategy(fused_result)
        bank = FALLBACK_QUESTIONS.get(strategy, FALLBACK_QUESTIONS["general_checkin"])

        recent_questions = {
            turn.content.strip()
            for turn in (conversation_history or [])
            if turn.role == "assistant"
        }
        candidates = [question for question in bank if question not in recent_questions] or bank

        seed_text = f"{strategy}|{user_text}|{len(conversation_history or [])}"
        seed = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest(), 16)
        return candidates[seed % len(candidates)]

    def _build_opening_prompt(
        self,
        emotion: str,
        anchor_question: str,
        confidence: Optional[float],
    ) -> str:
        """Prompt for LLM: CNN dominant label + fixed line as tone anchor (not to copy verbatim)."""
        if confidence is None:
            conf_note = "not available"
        elif confidence >= 0.7:
            conf_note = "relatively high"
        elif confidence >= 0.45:
            conf_note = "moderate"
        else:
            conf_note = "lower"

        emotion_guide = OPENING_EMOTION_GUIDES.get(
            emotion, OPENING_EMOTION_GUIDES["_default"]
        )

        return f"""{self.system_prompt}

{emotion_guide}

OPENING MOMENT (no user text yet — only a face snapshot):
- Dominant read from the expression CNN: **{emotion}**
- Confidence in that read: **{conf_note}**
- Tone and goal anchor (do **not** copy wording; capture the same intent in fresh words):
  "{anchor_question}"

GLOBAL OPENING RULES:
- Do not recycle a generic "what caught … attention" scaffold; it reads the same for different emotions.
- Match the **{emotion}** direction above, not a neighboring emotion.

INSTRUCTIONS:
1. Write exactly ONE short opening question MoodSync could ask to start the chat.
2. Gently echo the possible mood without claiming certainty about their inner life.
3. Aim for 8 to 20 words. Vary sentence openings ("What", "Where", "How", "Who") so lines do not all sound alike.
4. Output ONLY the question — no quotes, bullets, labels, or explanation.

YOUR QUESTION:"""

    def generate_opening_question(self, visual_result) -> QuestionResult:
        """
        First question after a face capture.

        Tries Ollama using the CNN dominant label plus the canonical opening line as a
        tone anchor; falls back to that fixed string if Ollama is missing, errors, or
        returns an invalid question.
        """
        face_ok = bool(getattr(visual_result, "face_detected", True))
        emotion = self._normalize_emotion(
            visual_result.emotion_label if face_ok else "neutral"
        )
        anchor = OPENING_ANCHOR_PROMPTS.get(emotion, DEFAULT_OPENING_ANCHOR)
        confidence = (
            float(getattr(visual_result, "confidence", 0.0) or 0.0) if face_ok else None
        )
        prompt = self._build_opening_prompt(emotion, anchor, confidence)
        raw_output = ""
        opening_temp = min(0.92, float(self.temperature) + 0.12)

        try:
            ollama_client = _get_ollama_client()
            if ollama_client is None:
                raise RuntimeError("Ollama Python package is not installed")

            response = ollama_client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                options={
                    "temperature": opening_temp,
                    "num_predict": self.max_tokens,
                    "num_ctx": 2048,
                    "stop": ["\n", "USER:", "ASSISTANT:", "SYSTEM:"],
                },
            )
            raw_output = (response["message"]["content"] or "").strip()
            question = self._clean_output(raw_output)

            if not self._is_valid_opening_question(question, emotion):
                response = ollama_client.chat(
                    model=self.model,
                    messages=[
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": question or anchor},
                        {
                            "role": "user",
                            "content": (
                                "Rewrite as exactly one natural question (8–20 words). "
                                "Do not use 'caught/catch your attention' or any 'what caught … attention' pattern. "
                                f"Stay faithful to **{emotion}** as in the EMOTION-SPECIFIC DIRECTION (no wrong-emotion words). "
                                "No explanation."
                            ),
                        },
                    ],
                    options={
                        "temperature": max(0.25, opening_temp - 0.15),
                        "num_predict": self.max_tokens,
                        "stop": ["\n"],
                    },
                )
                raw_output = (response["message"]["content"] or "").strip()
                question = self._clean_output(raw_output)

            if self._is_valid_opening_question(question, emotion):
                return QuestionResult(
                    question=question,
                    reasoning=f"Ollama opening from CNN cue: {emotion}",
                    strategy_used="visual_first_impression_ollama",
                    raw_llm_output=raw_output,
                )
        except Exception as exc:
            return QuestionResult(
                question=anchor,
                reasoning=(
                    f"Opening template (visual={emotion}); Ollama unavailable or error: {exc}"
                ),
                strategy_used="visual_first_impression",
                raw_llm_output=raw_output,
            )

        return QuestionResult(
            question=anchor,
            reasoning=(
                f"Opening template (visual={emotion}); Ollama output failed validation "
                f"(shape, generic attention scaffold, or emotion-lexicon mismatch) after retry."
            ),
            strategy_used="visual_first_impression",
            raw_llm_output=raw_output,
        )


# =============================================================================
# CONVERSATION MANAGER (Session State Helper)
# =============================================================================

class ConversationManager:
    """
    Manages conversation history and session state.
    Useful for Streamlit session_state integration.
    """

    def __init__(self, max_history: int = 50):
        self.history: List[ChatTurn] = []
        self.max_history = max_history
        self.session_start = datetime.now().isoformat()

    def add_turn(self, role: str, content: str, emotion_state: Optional[Dict] = None):
        """Add a turn to the conversation."""
        turn = ChatTurn(
            timestamp=datetime.now().isoformat(),
            role=role,
            content=content,
            emotion_state=emotion_state
        )
        self.history.append(turn)

        # Trim if too long
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

    def get_history(self) -> List[ChatTurn]:
        return self.history

    def to_dict(self) -> Dict:
        return {
            "session_start": self.session_start,
            "turn_count": len(self.history),
            "turns": [t.to_dict() for t in self.history]
        }

    def save(self, path: str | Path):
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "ConversationManager":
        in_path = Path(path)
        with in_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        mgr = cls()
        mgr.session_start = data["session_start"]
        mgr.history = [ChatTurn(**t) for t in data["turns"]]
        return mgr


# =============================================================================
# DEMO / TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MoodSyncAI - Generative Question Engine Demo")
    print("=" * 70)
    print()
    print("NOTE: This demo requires Ollama running with llama3.1:8b pulled.")
    print("Commands:")
    print("  ollama serve")
    print("  ollama pull llama3.1:8b")
    print()

    # Mock FusionResult for testing (simulating real pipeline output)
    class MockFusionResult:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    # Scenario 1: Strong mismatch
    mismatch_fusion = MockFusionResult(
        fused_emotion_label="sadness",
        fused_emotion_confidence=0.58,
        mismatch_detected=True,
        mismatch_confidence=0.78,
        congruence_score=0.25,
        visual_dominant="sadness",
        text_dominant="neutral",
        text_sentiment="POSITIVE",
        context_summary="User's face shows sadness but their words express positive sentiment."
    )

    # Scenario 2: Aligned positive
    aligned_fusion = MockFusionResult(
        fused_emotion_label="joy",
        fused_emotion_confidence=0.82,
        mismatch_detected=False,
        mismatch_confidence=0.12,
        congruence_score=0.91,
        visual_dominant="joy",
        text_dominant="joy",
        text_sentiment="POSITIVE",
        context_summary="Visual and text signals are aligned. User appears genuinely joyful."
    )

    # Scenario 3: Distressed
    distressed_fusion = MockFusionResult(
        fused_emotion_label="anger",
        fused_emotion_confidence=0.71,
        mismatch_detected=False,
        mismatch_confidence=0.20,
        congruence_score=0.75,
        visual_dominant="anger",
        text_dominant="anger",
        text_sentiment="NEGATIVE",
        context_summary="User appears angry both visually and verbally."
    )

    # Initialize engine
    engine = GenerativeQuestionEngine(
        model="llama3.1:8b",
        temperature=0.7,
        max_tokens=50
    )

    # Conversation manager
    convo = ConversationManager()
    convo.add_turn("assistant", "Hey, how are you feeling today?")
    convo.add_turn("user", "I'm fine, everything is going really well.")

    scenarios = [
        ("MISMATCH (Sad face + 'I'm fine')", mismatch_fusion),
        ("ALIGNED (Happy + Positive)", aligned_fusion),
        ("DISTRESSED (Angry + Negative)", distressed_fusion),
    ]

    for name, fusion in scenarios:
        print(f"\n{'─' * 60}")
        print(f"SCENARIO: {name}")
        print(f"{'─' * 60}")
        print(f"Context: {fusion.context_summary}")
        print(f"Mismatch: {fusion.mismatch_detected} ({fusion.mismatch_confidence:.1%})")
        print(f"Congruence: {fusion.congruence_score:.2f}")
        print()

        result = engine.generate_question(
            fused_result=fusion,
            conversation_history=convo.get_history(),
            user_text="I'm fine, everything is going really well."
        )

        print(f"Strategy: {result.strategy_used}")
        print(f"Question: {result.question}")
        print(f"Reasoning: {result.reasoning}")

    # Opening question demo
    print(f"\n{'─' * 60}")
    print("OPENING QUESTION (Visual-first)")
    print(f"{'─' * 60}")

    class MockVisualResult:
        def __init__(self, label, detected):
            self.emotion_label = label
            self.face_detected = detected

    for emotion in ["sadness", "joy", "neutral"]:
        vis = MockVisualResult(emotion, True)
        opening = engine.generate_opening_question(vis)
        print(f"Visual={emotion:>8} → {opening.question}")

    print("\nDemo complete.")
