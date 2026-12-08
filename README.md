# 📓 NotebookLM Pro Studio (Streamlit + Groq + Free Local Mode + Video Overviews)

A complete, modern **Google NotebookLM clone** built with Python and **Streamlit** featuring a glassmorphic dark UI, prominent multi-format **Upload Center**, **Video Overviews (.mp4)**, **Audio Overviews (.mp3)**, **Interactive Quizzes & Flashcards**, and **100% Free No-API-Key Mode** with optional **Groq API** or **Ollama** acceleration.

## ✨ Key Features

- **Prominent Upload Center**: Drag-and-drop **PDF, DOCX, TXT, Markdown, CSV, JSON, Code, Video (MP4/WebM), Audio (MP3/WAV/M4A)**, import **YouTube / Website URLs**, or paste raw text.
- **🎬 Video Overviews (Narrated HD MP4)**: Automatically turns your sources into a 1280×720 narrated explainer video (`Explainer` or `Short` format) — works with or without an API key.
- **🎧 Audio Overviews (2-Host Podcast)**: Generates a two-host Deep Dive podcast (`Alex` & `Maya`) with downloadable `.mp3` and transcript.
- **3 AI Modes**:
  1. **Free Local (No API Key)** — Works immediately with zero cost (BM25 + Extractive AI + Edge-TTS).
  2. **Groq API** — Ultra-fast inference (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, plus `whisper-large-v3-turbo` for video/audio transcription).
  3. **Ollama (Local LLM)** — Fully offline local models.
- **Custom Personas & Length**: Switch between *Research Analyst*, *Exam Tutor*, *Executive Briefer*, *ELI5 Explainer*, and *Critical Reviewer*.
- **Full Studio Suite**: Study Guide, Briefing Doc, FAQ, Timeline, Mind Map, Data Table, Interactive Flashcards, Graded MCQ Quiz, and SQLite multi-notebook persistence.

## 🚀 Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/notebooklm-pro.git
cd notebooklm-pro
python -m venv venv
# Windows: venv\Scripts\activate | macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
