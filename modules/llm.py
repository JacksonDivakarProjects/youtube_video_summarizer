"""
Intent classifier using Groq – reliable, minimal labels.
"""

import logging
from groq import Groq
from config import GROQ_API_KEY, MODEL_NAME

logger = logging.getLogger(__name__)

_groq = None

def _get_groq():
    global _groq
    if _groq is None:
        _groq = Groq(api_key=GROQ_API_KEY)
    return _groq

INTENT_PROMPT = """Classify the user message into exactly one of these intents:
- "summarize" – user wants a comprehensive summary of the video content.
- "qa" – user is asking any question about the video, requesting analysis, application of a principle, framework, or concept, or any request that should be answered using the transcript. Includes broad requests like "apply various principles", "extract key lessons", "what can I learn", etc.
- "help" – user asks what the bot can do or for instructions.
- "greeting" – casual social message (hello, thanks, bye, etc.).
- "unknown" – anything else or unclear.

Reply with ONLY the intent word, no punctuation."""

async def classify_intent(user_message: str) -> str:
    groq = _get_groq()
    try:
        resp = groq.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": INTENT_PROMPT},
                {"role": "user", "content": user_message}
            ],
            temperature=0.0,
            max_tokens=10,
        )
        intent = resp.choices[0].message.content.strip().lower()
        valid = {"summarize", "qa", "help", "greeting", "unknown"}
        if intent not in valid:
            intent = "unknown"
        logger.info("Intent: '%s' → %s", user_message[:60], intent)
        return intent
    except Exception as e:
        logger.error("Intent classification failed: %s", e)
        return "unknown"