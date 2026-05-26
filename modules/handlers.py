"""
Telegram handlers – intent‑routed YouTube video Q&A with captions + audio fallback.
"""

import logging
import os
import json as json_module
import re as re_module
from datetime import datetime
from telegram import Update
from telegram.ext import ContextTypes
from modules.youtube import extract_video_id, get_video_info
from modules.transcript import get_transcript
from modules.llm import classify_intent
from groq import Groq
from config import GROQ_API_KEY, MODEL_NAME
import tiktoken

logger = logging.getLogger(__name__)

_groq = None
TRANSCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "transcripts")
INDEX_FILE = os.path.join(TRANSCRIPTS_DIR, "index.json")

# ── Groq rate limit ──────────────────────────────────────────────────────
MAX_INPUT_TOKENS = 4500
RESPONSE_MAX_TOKENS = 1500

_tokenizer = tiktoken.get_encoding("cl100k_base")

# ── Per‑chat state ──────────────────────────────────────────────────────
active_video_per_chat: dict[int, str] = {}
processing_chats: set[int] = set()
queued_questions: dict[int, str] = {}


def count_tokens(text: str) -> int:
    return len(_tokenizer.encode(text))


def truncate_transcript_to_tokens(transcript: str, max_tokens: int) -> str:
    tokens = _tokenizer.encode(transcript)
    if len(tokens) <= max_tokens:
        return transcript
    return _tokenizer.decode(tokens[:max_tokens], errors="replace")


def _get_groq():
    global _groq
    if _groq is None:
        _groq = Groq(api_key=GROQ_API_KEY)
    return _groq


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ── Transcript storage ────────────────────────────────────────────────────
def _save_transcript(video_id: str, title: str, url: str, transcript: str):
    os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)
    txt_path = os.path.join(TRANSCRIPTS_DIR, f"{video_id}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(transcript)

    index = {}
    if os.path.exists(INDEX_FILE):
        with open(INDEX_FILE, "r", encoding="utf-8") as f:
            try:
                index = json_module.load(f)
            except json_module.JSONDecodeError:
                index = {}

    index[video_id] = {
        "title": title,
        "url": url,
        "saved_at": datetime.now().isoformat(),
        "chars": len(transcript),
    }

    if len(index) > 10:
        oldest = sorted(index.keys(), key=lambda k: index[k]["saved_at"])[0]
        old_path = os.path.join(TRANSCRIPTS_DIR, f"{oldest}.txt")
        if os.path.exists(old_path):
            os.remove(old_path)
        del index[oldest]

    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json_module.dump(index, f, indent=2)

    logger.info("Saved transcript for %s", video_id)


def _load_transcript(video_id: str) -> str | None:
    txt_path = os.path.join(TRANSCRIPTS_DIR, f"{video_id}.txt")
    if not os.path.exists(txt_path):
        return None
    with open(txt_path, "r", encoding="utf-8") as f:
        return f.read()


def _get_active_transcript(chat_id: int) -> str | None:
    vid = active_video_per_chat.get(chat_id)
    if not vid:
        return None
    return _load_transcript(vid)


def _get_active_video_title(chat_id: int) -> str | None:
    vid = active_video_per_chat.get(chat_id)
    if not vid or not os.path.exists(INDEX_FILE):
        return None
    with open(INDEX_FILE, "r", encoding="utf-8") as f:
        index = json_module.load(f)
    return index.get(vid, {}).get("title")


# ── Prompts ──────────────────────────────────────────────────────────────
SUMMARY_PROMPT = """You are an expert video summarizer. Below is the transcript of a YouTube video.

TRANSCRIPT:
{transcript}

INSTRUCTIONS:
- Identify every distinct topic the speaker discusses.
- For each topic, write a detailed yet concise summary capturing all key points, arguments, data, examples, and advice.
- Return ONLY a valid JSON object where each key is a topic heading and the value is the summary. No other text.
- Example: {{"Topic 1": "Summary of topic 1...", "Topic 2": "Summary of topic 2..."}}

JSON OUTPUT:"""

QA_PROMPT = """You are an expert analyst. Below is the transcript of a YouTube video.

TRANSCRIPT:
{transcript}

USER REQUEST: {question}

INSTRUCTIONS:
- Fulfill the user's request using ONLY information from the transcript.
- If the request is broad (e.g., "apply various principles", "extract key lessons", "give me the most efficient answer"), do the following:
    * Identify the core principles, frameworks, or strategies that the speaker explicitly or implicitly teaches.
    * Present them as a concise, bulleted list (using "-" for bullets). Each bullet should state the principle and its practical application in one or two sentences.
    * Do NOT simply list the topics from the video. Instead, synthesise the underlying rules or mental models the speaker advocates.
- If the user asks a specific question, answer it directly with supporting quotes.
- Use plain text only. No markdown, no HTML, no bold/italic markers.
- Be thorough but ruthlessly concise. Avoid filler phrases like "The speaker mentions...".

ANSWER:"""

HELP_TEXT = (
    "👋 <b>YouTube Video Q&A Bot</b>\n\n"
    "• <b>Paste a YouTube link</b> → I'll save the transcript.\n"
    "• Then ask me anything: summarize, ask questions, apply frameworks like Pareto.\n"
    "• I answer using ONLY the video's content."
)

GREETING_REPLIES = {
    "hi": "Hello! 👋 Send me a YouTube link and I'll help you explore the video.",
    "hello": "Hi there! Paste a YouTube link to get started.",
    "hey": "Hey! Ready to dive into a video? Just send the link.",
    "thanks": "You're welcome! 😊",
    "thank you": "Happy to help!",
    "bye": "Goodbye! Feel free to return anytime.",
    "goodbye": "See you later!",
    "good morning": "Good morning! Send a link when you're ready.",
    "good evening": "Good evening! Paste a YouTube link to begin.",
}


# ── Handler functions ────────────────────────────────────────────────────
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(HELP_TEXT, parse_mode="HTML")


async def _process_video(update: Update, video: dict):
    chat_id = update.effective_chat.id
    processing_chats.add(chat_id)

    try:
        await update.message.reply_text("📝 Processing video…")
        transcript = await get_transcript(video["video_id"], video["url"])

        if not transcript:
            await update.message.reply_text(
                "❌ Could not retrieve transcript. "
                "The video may not have captions and audio download failed.\n\n"
                "If this happens often, the bot's cookies may have expired. "
                "Please contact the admin to refresh them.",
                parse_mode="HTML",
            )
            processing_chats.discard(chat_id)
            return

        _save_transcript(video["video_id"], video["title"], video["url"], transcript)
        active_video_per_chat[chat_id] = video["video_id"]

        mins = video.get("duration_sec", 0) // 60
        secs = video.get("duration_sec", 0) % 60
        dur = f"{mins}m {secs}s" if video.get("duration_sec", 0) > 0 else "unknown"

        await update.message.reply_text(
            f"✅ <b>{_esc(video['title'])}</b> ({dur}) is ready.\n"
            "You can now ask me anything about this video.",
            parse_mode="HTML",
        )
    finally:
        processing_chats.discard(chat_id)
        if chat_id in queued_questions:
            q = queued_questions.pop(chat_id)
            await _answer_question(update, q)


async def _answer_question(update: Update, user_question: str):
    chat_id = update.effective_chat.id
    transcript = _get_active_transcript(chat_id)
    if not transcript:
        await update.message.reply_text(
            "ℹ️ No video loaded. Please paste a YouTube link first.", parse_mode="HTML"
        )
        return

    title = _get_active_video_title(chat_id) or "the video"
    await update.message.reply_text(
        f"🔍 Searching <b>{_esc(title)}</b>…", parse_mode="HTML"
    )

    groq = _get_groq()
    truncated = truncate_transcript_to_tokens(
        transcript,
        MAX_INPUT_TOKENS
        - count_tokens(QA_PROMPT.replace("{transcript}", "").replace("{question}", user_question))
        - 50,
    )
    prompt = QA_PROMPT.format(transcript=truncated, question=user_question)

    try:
        resp = groq.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=RESPONSE_MAX_TOKENS,
        )
        answer = resp.choices[0].message.content.strip()
    except Exception as e:
        await update.message.reply_text(f"❌ Error: {e}")
        return

    safe_answer = _esc(answer)
    full_msg = f"🎥 <b>{_esc(title)}</b>\n\n{safe_answer}"

    while full_msg:
        if len(full_msg) <= 4000:
            await update.message.reply_text(full_msg, parse_mode="HTML")
            break
        split_at = full_msg.rfind("\n", 0, 4000)
        if split_at == -1:
            split_at = 4000
        await update.message.reply_text(full_msg[:split_at], parse_mode="HTML")
        full_msg = full_msg[split_at:].lstrip("\n")


async def _handle_summarize(update: Update):
    chat_id = update.effective_chat.id
    transcript = _get_active_transcript(chat_id)
    if not transcript:
        await update.message.reply_text(
            "ℹ️ No video loaded. Please paste a YouTube link first.", parse_mode="HTML"
        )
        return

    title = _get_active_video_title(chat_id) or "the video"
    await update.message.reply_text(
        f"🤖 Summarizing <b>{_esc(title)}</b>…", parse_mode="HTML"
    )

    groq = _get_groq()
    truncated = truncate_transcript_to_tokens(
        transcript,
        MAX_INPUT_TOKENS - count_tokens(SUMMARY_PROMPT.replace("{transcript}", "")) - 50,
    )
    prompt = SUMMARY_PROMPT.format(transcript=truncated)

    try:
        resp = groq.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=RESPONSE_MAX_TOKENS,
        )
        raw = resp.choices[0].message.content.strip()
    except Exception as e:
        await update.message.reply_text(f"❌ Error: {e}")
        return

    # Parse JSON with fallback
    try:
        topics = json_module.loads(raw)
    except json_module.JSONDecodeError:
        match = re_module.search(r"\{.*\}", raw, re_module.DOTALL)
        if match:
            try:
                topics = json_module.loads(match.group())
            except json_module.JSONDecodeError:
                await update.message.reply_text(
                    f"❌ Could not parse summary. Raw:\n{raw[:500]}"
                )
                return
        else:
            await update.message.reply_text(
                f"❌ Could not parse summary. Raw:\n{raw[:500]}"
            )
            return

    if not isinstance(topics, dict):
        await update.message.reply_text("ℹ️ No topics found in this video.")
        return

    msg = f"📹 <b>{_esc(title)}</b>\n\n"
    for topic, summary in topics.items():
        msg += f"🔹 <b>{_esc(topic)}</b>\n{_esc(str(summary))}\n\n"

    while msg:
        if len(msg) <= 4000:
            await update.message.reply_text(msg, parse_mode="HTML")
            break
        split_at = msg.rfind("\n", 0, 4000)
        if split_at == -1:
            split_at = 4000
        await update.message.reply_text(msg[:split_at], parse_mode="HTML")
        msg = msg[split_at:].lstrip("\n")


# ── Main message handler ─────────────────────────────────────────────────
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.text:
        return

    user_text = update.message.text.strip()
    chat_id = update.effective_chat.id

    # 1. Quick greeting keyword check
    lowered = user_text.lower().rstrip("!.,;:?")
    if lowered in GREETING_REPLIES:
        await update.message.reply_text(GREETING_REPLIES[lowered], parse_mode="HTML")
        return

    # 2. YouTube URL
    video_id = extract_video_id(user_text)
    if video_id:
        if chat_id in processing_chats:
            await update.message.reply_text("⏳ Already processing a video — please wait…")
            return
        await update.message.reply_text("🔍 Looking up video…")
        video = get_video_info(video_id)
        if not video:
            video = {
                "video_id": video_id,
                "title": "Unknown Video",
                "url": f"https://www.youtube.com/watch?v={video_id}",
                "duration_sec": 0,
            }
        await _process_video(update, video)
        return

    # 3. During processing → queue
    if chat_id in processing_chats:
        queued_questions[chat_id] = user_text
        await update.message.reply_text(
            "⏳ Still processing the video — I'll answer your question as soon as it's ready."
        )
        return

    # 4. Intent classification
    intent = await classify_intent(user_text)

    if intent == "greeting":
        await update.message.reply_text(
            GREETING_REPLIES.get(lowered, "Hello! Send me a YouTube link to get started. 👋"),
            parse_mode="HTML",
        )
        return

    if intent == "help":
        await update.message.reply_text(HELP_TEXT, parse_mode="HTML")
        return

    if intent == "summarize":
        await _handle_summarize(update)
        return

    if intent == "qa":
        await _answer_question(update, user_text)
        return

    # unknown
    await update.message.reply_text(HELP_TEXT, parse_mode="HTML")