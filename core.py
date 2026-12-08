import asyncio
import json
import os
import re
import tempfile
from typing import Dict, List, Tuple

import edge_tts
import requests
from bs4 import BeautifulSoup
from docx import Document
from groq import Groq
from pypdf import PdfReader
from youtube_transcript_api import YouTubeTranscriptApi

from local_engine import (
    local_flashcards,
    local_grounded_qa,
    local_notebook_overview,
    local_podcast_script,
    local_quiz,
    local_studio_artifact,
    local_video_slides,
    retrieve_bm25,
)
from video_studio import build_video_overview_mp4

GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
MAX_CONTEXT_CHARS = 28000

PERSONA_PROMPTS = {
    "Research Analyst (Default)": "Be analytical, structured, and strictly evidence-based.",
    "Exam Tutor": "Explain concepts clearly like a patient tutor, highlight exam-worthy points, and use simple analogies.",
    "Executive Briefer": "Be crisp, high-level, and action-oriented using bullet points and bold key takeaways.",
    "ELI5 Explainer": "Explain complex ideas in simple, everyday language that a beginner can immediately grasp.",
    "Critical Reviewer": "Highlight assumptions, limitations, counterarguments, and evidence gaps present in the sources.",
}

LENGTH_PROMPTS = {
    "Concise": "Keep your response brief (3-5 sentences or short bullets).",
    "Balanced": "Provide a well-structured, medium-length explanation.",
    "Detailed": "Provide a thorough, comprehensive breakdown covering all nuances.",
}


# ==================== SOURCE EXTRACTION (DOCS + VIDEO + AUDIO + URL + YOUTUBE) ====================
def extract_text_from_file(uploaded_file, groq_api_key: str = "") -> Tuple[str, str, str]:
    """Extracts text from PDF, DOCX, TXT, MD, CSV, JSON, code, Audio, or Video (MP4/WebM) files."""
    name = uploaded_file.name
    ext = os.path.splitext(name)[1].lower()

    if ext == ".pdf":
        reader = PdfReader(uploaded_file)
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = page.extract_text() or ""
            if txt.strip():
                pages.append(f"[Page {idx}]\n{txt.strip()}")
        return name, "\n\n".join(pages), "pdf"

    if ext == ".docx":
        doc = Document(uploaded_file)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        return name, "\n\n".join(paragraphs), "docx"

    if ext in {".txt", ".md", ".csv", ".py", ".json", ".html", ".xml", ".js", ".cpp"}:
        raw = uploaded_file.read()
        content = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        return name, content.strip(), "text"

    if ext in {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".mp4", ".webm", ".mpeg", ".mpga"}:
        if not groq_api_key.strip():
            raise ValueError(
                "Audio & Video file transcription (MP4/WebM/MP3/WAV) requires a free Groq API Key (Whisper Large V3 Turbo). "
                "Add your key in the sidebar, or import a YouTube URL (which works without an API key!)."
            )
        client = Groq(api_key=groq_api_key.strip())
        transcription = client.audio.transcriptions.create(
            file=(name, uploaded_file.getvalue()),
            model="whisper-large-v3-turbo",
            response_format="text",
        )
        stype = "video" if ext in {".mp4", ".webm", ".mpeg"} else "audio"
        return name, str(transcription).strip(), stype

    raise ValueError(f"Unsupported file type: {ext}")


def extract_youtube_id(url: str) -> str:
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11})(?:[&?/#]|$)",
        r"youtu\.be\/([0-9A-Za-z_-]{11})",
        r"shorts\/([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url.strip())
        if match:
            return match.group(1)
    return ""


def extract_text_from_url(url: str) -> Tuple[str, str, str]:
    url = url.strip()
    yt_id = extract_youtube_id(url)

    if yt_id:
        try:
            api = YouTubeTranscriptApi()
            if hasattr(api, "fetch"):
                fetched = api.fetch(yt_id)
                full_text = " ".join(
                    chunk.text if hasattr(chunk, "text") else chunk["text"] for chunk in fetched
                )
            else:
                transcript_list = YouTubeTranscriptApi.get_transcript(yt_id)
                full_text = " ".join(chunk["text"] for chunk in transcript_list)
        except Exception:
            transcript_list = YouTubeTranscriptApi.get_transcript(yt_id)
            full_text = " ".join(chunk["text"] for chunk in transcript_list)
        return f"YouTube ({yt_id})", full_text.strip(), "youtube"

    headers = {"User-Agent": "Mozilla/5.0 (compatible; NotebookLMPro/2.0)"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()
    title = soup.title.string.strip() if soup.title and soup.title.string else url
    lines = [line.strip() for line in soup.get_text(separator="\n").splitlines() if line.strip()]
    return f"Web: {title[:50]}", "\n".join(lines), "web"


# ==================== CONTEXT & LLM CALLER ====================
def build_smart_context(sources: List[Dict[str, str]], query: str = "", max_chars: int = MAX_CONTEXT_CHARS) -> str:
    if not sources:
        return ""
    combined = "\n\n".join(f'<source name="{s["name"]}">\n{s["content"]}\n</source>' for s in sources)
    if len(combined) <= max_chars:
        return combined
    if query.strip():
        chunks = retrieve_bm25(query, sources, top_k=14, chunk_size=220)
        return "\n\n".join(f'<source name="{c["source"]}">\n{c["text"]}\n</source>' for c in chunks)[:max_chars]
    per_source = max(1000, max_chars // len(sources))
    return "\n\n".join(f'<source name="{s["name"]}">\n{s["content"][:per_source]}\n</source>' for s in sources)


def _parse_json_safe(raw_text: str):
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(1))
        raise


def call_llm(
    provider: str,
    prompt: str,
    system_instruction: str = "",
    api_key: str = "",
    model: str = DEFAULT_GROQ_MODEL,
    temperature: float = 0.25,
    json_mode: bool = False,
    ollama_url: str = "http://localhost:11434",
) -> str:
    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})

    if provider == "Groq API":
        if not api_key or not api_key.strip():
            raise ValueError("Missing GROQ_API_KEY.")
        client = Groq(api_key=api_key.strip())
        kwargs = {"model": model, "messages": messages, "temperature": temperature}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        completion = client.chat.completions.create(**kwargs)
        return completion.choices[0].message.content or ""

    if provider == "Ollama (Local LLM)":
        payload = {"model": model or "llama3.2", "messages": messages, "stream": False, "options": {"temperature": temperature}}
        if json_mode:
            payload["format"] = "json"
        resp = requests.post(f"{ollama_url.rstrip('/')}/api/chat", json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "")

    raise ValueError(f"Unsupported provider: {provider}")


def _use_local(provider: str, api_key: str) -> bool:
    return provider == "Free Local (No API Key)" or (provider == "Groq API" and not api_key.strip())


# ==================== NOTEBOOKLM CORE FEATURES ====================
def generate_notebook_overview(sources, provider="Free Local (No API Key)", api_key="", model=DEFAULT_GROQ_MODEL, ollama_url="http://localhost:11434") -> Dict:
    if not sources:
        return {"summary": "Upload or select at least one source to generate your Notebook Guide.", "topics": [], "questions": []}
    if _use_local(provider, api_key):
        return local_notebook_overview(sources)

    context = build_smart_context(sources)
    prompt = f"""Analyze the provided sources and return a JSON object with exactly three keys:
1. "summary": A crisp 3-4 sentence executive overview synthesizing all active sources.
2. "topics": A list of 4-5 short topic tags (2-3 words each).
3. "questions": A list of 3 insightful, specific questions a researcher would ask about these sources.

SOURCES:
{context}
"""
    raw = call_llm(provider, prompt, "You are NotebookLM. Return ONLY valid JSON.", api_key, model, 0.3, True, ollama_url)
    try:
        data = _parse_json_safe(raw)
        return {"summary": data.get("summary", raw), "topics": data.get("topics", []), "questions": data.get("questions", [])}
    except Exception:
        return {"summary": raw, "topics": [], "questions": []}


def ask_grounded_question(
    query: str,
    sources: List[Dict[str, str]],
    chat_history: List[Dict[str, str]],
    provider: str = "Free Local (No API Key)",
    api_key: str = "",
    model: str = DEFAULT_GROQ_MODEL,
    ollama_url: str = "http://localhost:11434",
    persona: str = "Research Analyst (Default)",
    length_pref: str = "Balanced",
) -> str:
    if not sources:
        return "⚠️ No sources are selected. Upload a file or check a source in the left panel."
    if _use_local(provider, api_key):
        return local_grounded_qa(query, sources)

    context = build_smart_context(sources, query=query)
    persona_rule = PERSONA_PROMPTS.get(persona, "")
    length_rule = LENGTH_PROMPTS.get(length_pref, "")
    system_instruction = (
        "You are an AI research assistant modeled after Google NotebookLM. "
        "Answer user questions STRICTLY using facts in the provided <source> blocks. "
        "Cite every factual claim inline using the exact source name in brackets, e.g., [Source Name]. "
        "If the sources do not contain the answer, state clearly: "
        "'The selected sources do not contain information to answer this question.' "
        f"{persona_rule} {length_rule}"
    )
    history_text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in chat_history[-6:])
    prompt = f"ACTIVE SOURCES:\n{context}\n\nRECENT CONVERSATION:\n{history_text}\n\nUSER QUESTION:\n{query}"
    return call_llm(provider, prompt, system_instruction, api_key, model, 0.2, False, ollama_url)


def generate_studio_artifact(artifact_type, sources, provider="Free Local (No API Key)", api_key="", model=DEFAULT_GROQ_MODEL, ollama_url="http://localhost:11434") -> str:
    if not sources:
        return "⚠️ Select at least one source first."
    if _use_local(provider, api_key):
        return local_studio_artifact(artifact_type, sources)

    instructions = {
        "Study Guide": "Create a comprehensive Study Guide: 1) Short-Answer Quiz (5 questions + Answer Key), 2) 3 Essay Prompts, 3) Glossary of Key Terms.",
        "Briefing Doc": "Create an Executive Briefing Document: 1) Executive Summary, 2) Key Themes & Findings with [Source Name] citations, 3) Notable Data/Quotes.",
        "FAQ": "Generate 8 detailed Frequently Asked Questions (FAQ) with thorough, cited answers.",
        "Timeline": "Extract a chronological Timeline of dates, milestones, or sequential stages with dates/stages in bold.",
        "Mind Map": "Create a hierarchical Concept Mind Map using an indented ASCII tree inside a ```text``` block plus a brief summary of connections.",
        "Data Table": "Synthesize the key facts, entities, metrics, or comparisons from the sources into a clean, well-structured Markdown Table with citations.",
    }
    context = build_smart_context(sources)
    prompt = f"Task: {instructions[artifact_type]}\nCite sources inline using [Source Name]. Rely strictly on the sources.\n\nSOURCES:\n{context}"
    return call_llm(provider, prompt, "You are NotebookLM Studio. Produce polished Markdown.", api_key, model, 0.3, False, ollama_url)


def generate_flashcards(sources, provider="Free Local (No API Key)", api_key="", model=DEFAULT_GROQ_MODEL, ollama_url="http://localhost:11434") -> List[Dict[str, str]]:
    if not sources:
        return []
    if _use_local(provider, api_key):
        return local_flashcards(sources)
    context = build_smart_context(sources)
    prompt = f'Generate 6 study flashcards strictly from the sources. Return JSON: {{"cards": [{{"question": "...", "answer": "... [Source Name]"}}]}}.\n\nSOURCES:\n{context}'
    raw = call_llm(provider, prompt, "Return ONLY valid JSON.", api_key, model, 0.3, True, ollama_url)
    try:
        data = _parse_json_safe(raw)
        cards = data.get("cards", data) if isinstance(data, dict) else data
        if isinstance(cards, list) and cards:
            return cards
    except Exception:
        pass
    return local_flashcards(sources)


def generate_quiz(sources, provider="Free Local (No API Key)", api_key="", model=DEFAULT_GROQ_MODEL, ollama_url="http://localhost:11434") -> List[Dict]:
    if not sources:
        return []
    if _use_local(provider, api_key):
        return local_quiz(sources)
    context = build_smart_context(sources)
    prompt = f"""Generate 5 multiple-choice quiz questions strictly from the sources.
Return JSON: {{"quiz": [{{"question": "...", "options": ["A", "B", "C", "D"], "answer": "exact matching option text", "explanation": "brief explanation with [Source Name]"}}]}}.

SOURCES:
{context}
"""
    raw = call_llm(provider, prompt, "Return ONLY valid JSON.", api_key, model, 0.3, True, ollama_url)
    try:
        data = _parse_json_safe(raw)
        q = data.get("quiz", data) if isinstance(data, dict) else data
        if isinstance(q, list) and q:
            return q
    except Exception:
        pass
    return local_quiz(sources)


# ==================== AUDIO OVERVIEW (2-HOST PODCAST) ====================
async def _synthesize_podcast_mp3(dialogue: List[Dict[str, str]], output_path: str) -> None:
    voices = {"Alex": "en-US-AndrewNeural", "Maya": "en-US-AvaNeural"}
    with open(output_path, "wb") as outfile:
        for turn in dialogue:
            line = turn.get("text", "").strip()
            if not line:
                continue
            voice = voices.get(turn.get("speaker", "Alex"), "en-US-AndrewNeural")
            comm = edge_tts.Communicate(line, voice)
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    outfile.write(chunk["data"])


def generate_audio_overview(sources, focus_topic="", provider="Free Local (No API Key)", api_key="", model=DEFAULT_GROQ_MODEL, ollama_url="http://localhost:11434") -> Tuple[str, str]:
    if not sources:
        raise ValueError("Select at least one source first.")
    if _use_local(provider, api_key):
        dialogue = local_podcast_script(sources, focus_topic)
    else:
        context = build_smart_context(sources, query=focus_topic)
        focus_line = f"Focus specifically on: {focus_topic}." if focus_topic.strip() else ""
        prompt = f"""Write a natural 2-host Deep Dive podcast script ("Alex" and "Maya") discussing the sources.
12 to 16 snappy turns, grounded strictly in the sources. {focus_line}
Return JSON: {{"dialogue": [{{"speaker": "Alex", "text": "..."}}]}}.

SOURCES:
{context}
"""
        raw = call_llm(provider, prompt, "Return ONLY valid JSON.", api_key, model, 0.6, True, ollama_url)
        try:
            parsed = _parse_json_safe(raw)
            dialogue = parsed.get("dialogue", parsed) if isinstance(parsed, dict) else parsed
            if not isinstance(dialogue, list) or not dialogue:
                dialogue = local_podcast_script(sources, focus_topic)
        except Exception:
            dialogue = local_podcast_script(sources, focus_topic)

    transcript_md = "\n\n".join(f"**{t['speaker']}:** {t['text']}" for t in dialogue)
    tmp_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3").name
    try:
        asyncio.run(_synthesize_podcast_mp3(dialogue, tmp_path))
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(_synthesize_podcast_mp3(dialogue, tmp_path))
        loop.close()
    return tmp_path, transcript_md


# ==================== VIDEO OVERVIEW (NARRATED HD SLIDESHOW MP4) ====================
def generate_video_overview(
    sources: List[Dict[str, str]],
    focus_topic: str = "",
    style: str = "Explainer",
    provider: str = "Free Local (No API Key)",
    api_key: str = "",
    model: str = DEFAULT_GROQ_MODEL,
    ollama_url: str = "http://localhost:11434",
) -> Tuple[str, str]:
    if not sources:
        raise ValueError("Select at least one source first.")

    if _use_local(provider, api_key):
        slides = local_video_slides(sources, focus_topic, style)
    else:
        context = build_smart_context(sources, query=focus_topic)
        count = "3" if style == "Short" else "5"
        focus_line = f"Focus specifically on: {focus_topic}." if focus_topic.strip() else ""
        prompt = f"""Create a {count}-slide narrated Video Overview script ({style} format) strictly from the sources.
{focus_line}
Return JSON:
{{"slides": [{{"title": "Short Punchy Title", "bullets": ["Point 1", "Point 2"], "narration": "2-3 natural spoken sentences", "source": "Source Name"}}]}}

SOURCES:
{context}
"""
        raw = call_llm(provider, prompt, "Return ONLY valid JSON.", api_key, model, 0.5, True, ollama_url)
        try:
            parsed = _parse_json_safe(raw)
            slides = parsed.get("slides", parsed) if isinstance(parsed, dict) else parsed
            if not isinstance(slides, list) or not slides:
                slides = local_video_slides(sources, focus_topic, style)
        except Exception:
            slides = local_video_slides(sources, focus_topic, style)

    return build_video_overview_mp4(slides)
