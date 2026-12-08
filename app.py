import os
import streamlit as st
try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv():
        return False

from core import (
    DEFAULT_GROQ_MODEL,
    GROQ_MODELS,
    LENGTH_PROMPTS,
    PERSONA_PROMPTS,
    ask_grounded_question,
    extract_text_from_file,
    extract_text_from_url,
    generate_audio_overview,
    generate_flashcards,
    generate_notebook_overview,
    generate_quiz,
    generate_studio_artifact,
    generate_video_overview,
)
from database import NotebookDB

load_dotenv()

st.set_page_config(
    page_title="NotebookLM Pro Studio",
    page_icon="📓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== MODERN GLASSMORPHIC NOTEBOOKLM CSS ====================
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.1rem; padding-bottom: 2.5rem; max-width: 1500px; }
    .hero-upload {
        background: linear-gradient(135deg, rgba(138, 180, 248, 0.14), rgba(168, 85, 247, 0.10));
        border: 1.5px dashed rgba(138, 180, 248, 0.55);
        border-radius: 18px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.2rem;
    }
    .overview-card {
        background: linear-gradient(135deg, rgba(138, 180, 248, 0.11), rgba(30, 35, 48, 0.75));
        border: 1px solid rgba(138, 180, 248, 0.28);
        border-radius: 16px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 1rem;
    }
    .topic-pill {
        display: inline-block;
        background: rgba(138, 180, 248, 0.16);
        color: #A8C7FA;
        border: 1px solid rgba(138, 180, 248, 0.30);
        border-radius: 999px;
        padding: 0.2rem 0.72rem;
        font-size: 0.78rem;
        margin-right: 0.4rem;
        margin-top: 0.45rem;
    }
    .mode-badge {
        display: inline-block;
        background: rgba(52, 211, 153, 0.14);
        color: #6EE7B7;
        border: 1px solid rgba(52, 211, 153, 0.35);
        border-radius: 999px;
        padding: 0.28rem 0.85rem;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .flashcard-box {
        background: linear-gradient(145deg, rgba(255, 255, 255, 0.05), rgba(138, 180, 248, 0.06));
        border: 1px solid rgba(138, 180, 248, 0.25);
        border-radius: 14px;
        padding: 1.15rem;
        margin: 0.5rem 0;
        font-size: 1.02rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

db = NotebookDB()


def get_secret_or_env(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


def init_state():
    notebooks = db.list_notebooks()
    if not notebooks:
        first_id = db.create_notebook("My First Notebook")
        notebooks = db.list_notebooks()
    else:
        first_id = notebooks[0]["id"]

    env_groq = get_secret_or_env("GROQ_API_KEY", "")
    defaults = {
        "active_notebook_id": first_id,
        "provider": "Groq API" if env_groq else "Free Local (No API Key)",
        "groq_api_key": env_groq,
        "groq_model": DEFAULT_GROQ_MODEL,
        "ollama_url": get_secret_or_env("OLLAMA_BASE_URL", "http://localhost:11434"),
        "ollama_model": "llama3.2",
        "persona": "Research Analyst (Default)",
        "length_pref": "Balanced",
        "show_upload_center": False,
        "pending_prompt": None,
        "audio_path": None,
        "audio_transcript": "",
        "video_path": None,
        "video_transcript": "",
        "flashcards": [],
        "fc_index": 0,
        "fc_show_answer": False,
        "quiz": [],
        "quiz_submitted": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()

notebooks = db.list_notebooks()
notebook_map = {n["id"]: n for n in notebooks}
if st.session_state.active_notebook_id not in notebook_map:
    st.session_state.active_notebook_id = notebooks[0]["id"]

active_nb = notebook_map[st.session_state.active_notebook_id]
nb_id = active_nb["id"]
all_sources = db.list_sources(nb_id)
selected_sources = [s for s in all_sources if s["selected"]]


def active_model_name() -> str:
    if st.session_state.provider == "Groq API":
        return st.session_state.groq_model
    if st.session_state.provider == "Ollama (Local LLM)":
        return st.session_state.ollama_model
    return "local-bm25"


def refresh_overview(sources_list):
    active_list = [s for s in sources_list if s["selected"]]
    if not active_list:
        db.save_overview(nb_id, None)
        return
    with st.spinner("Synthesizing Notebook Guide..."):
        ov = generate_notebook_overview(
            sources=active_list,
            provider=st.session_state.provider,
            api_key=st.session_state.groq_api_key,
            model=active_model_name(),
            ollama_url=st.session_state.ollama_url,
        )
        db.save_overview(nb_id, ov)


def export_full_notebook_md() -> str:
    lines = [f"# 📓 {active_nb['title']}\n"]
    ov = active_nb.get("overview")
    if ov:
        lines.append("## ✨ Notebook Guide\n" + ov.get("summary", "") + "\n")
    lines.append("## 📚 Sources\n" + "\n".join(f"- {s['name']} ({s['source_type']})" for s in all_sources) + "\n")
    notes = db.list_notes(nb_id)
    if notes:
        lines.append("## 📝 Studio Notes & Artifacts\n")
        for n in notes:
            lines.append(f"### {n['title']}\n{n['content']}\n")
    msgs = db.list_messages(nb_id)
    if msgs:
        lines.append("## 💬 Chat History\n")
        for m in msgs:
            lines.append(f"**{m['role'].upper()}:** {m['content']}\n")
    return "\n".join(lines)


# ==================== LEFT SIDEBAR: NOTEBOOKS, ENGINE & SOURCE LIST ====================
with st.sidebar:
    st.markdown("## 📓 NotebookLM Pro")

    nb_ids = [n["id"] for n in notebooks]
    selected_nb_id = st.selectbox(
        "Workspace",
        options=nb_ids,
        index=nb_ids.index(nb_id),
        format_func=lambda i: notebook_map[i]["title"],
    )
    if selected_nb_id != nb_id:
        st.session_state.active_notebook_id = selected_nb_id
        st.session_state.audio_path = None
        st.session_state.video_path = None
        st.session_state.flashcards = []
        st.session_state.quiz = []
        st.rerun()

    b_new, b_del = st.columns(2)
    if b_new.button("➕ New", use_container_width=True):
        st.session_state.active_notebook_id = db.create_notebook(f"Notebook #{len(notebooks) + 1}")
        st.session_state.show_upload_center = True
        st.rerun()
    if b_del.button("🗑️ Delete", use_container_width=True, disabled=(len(notebooks) <= 1)):
        db.delete_notebook(nb_id)
        st.rerun()

    st.divider()

    # AI Engine & Custom Persona
    with st.expander("⚙️ AI Engine & Persona", expanded=(not st.session_state.groq_api_key)):
        provider = st.radio(
            "AI Mode",
            ["Groq API", "Free Local (No API Key)", "Ollama (Local LLM)"],
            index=["Groq API", "Free Local (No API Key)", "Ollama (Local LLM)"].index(st.session_state.provider),
        )
        st.session_state.provider = provider

        if provider == "Groq API":
            st.session_state.groq_api_key = st.text_input(
                "Groq API Key",
                value=st.session_state.groq_api_key,
                type="password",
                help="Free key at console.groq.com/keys. Leave blank for automatic Free Local Mode.",
            )
            model_choice = st.selectbox(
                "Groq Model",
                GROQ_MODELS + ["Custom..."],
                index=GROQ_MODELS.index(st.session_state.groq_model) if st.session_state.groq_model in GROQ_MODELS else len(GROQ_MODELS),
            )
            st.session_state.groq_model = (
                st.text_input("Custom Model ID", value=st.session_state.groq_model)
                if model_choice == "Custom..."
                else model_choice
            )
        elif provider == "Free Local (No API Key)":
            st.success("100% Free Local Mode active (No API key needed!).")
        else:
            st.session_state.ollama_url = st.text_input("Ollama URL", value=st.session_state.ollama_url)
            st.session_state.ollama_model = st.text_input("Ollama Model", value=st.session_state.ollama_model)

        st.session_state.persona = st.selectbox("Assistant Persona", list(PERSONA_PROMPTS.keys()), index=list(PERSONA_PROMPTS.keys()).index(st.session_state.persona))
        st.session_state.length_pref = st.select_slider("Response Length", options=list(LENGTH_PROMPTS.keys()), value=st.session_state.length_pref)

    st.divider()

    # Source Manager
    st.markdown(f"### 📚 Sources ({len(selected_sources)}/{len(all_sources)})")
    if st.button("➕ Upload / Add Sources", use_container_width=True, type="primary"):
        st.session_state.show_upload_center = not st.session_state.show_upload_center
        st.rerun()

    if all_sources:
        search_q = st.text_input("Filter sources", placeholder="Search by filename...", label_visibility="collapsed")
        sa1, sa2 = st.columns(2)
        if sa1.button("Select All", use_container_width=True):
            db.set_all_sources_selected(nb_id, True)
            st.rerun()
        if sa2.button("Deselect All", use_container_width=True):
            db.set_all_sources_selected(nb_id, False)
            st.rerun()

        filtered_sources = [s for s in all_sources if search_q.lower() in s["name"].lower()] if search_q else all_sources
        icons = {"pdf": "📕", "docx": "📘", "video": "🎬", "audio": "🎵", "youtube": "▶️", "web": "🌐", "paste": "📋", "note": "📝"}
        for src in filtered_sources:
            c1, c2 = st.columns([0.82, 0.18])
            ic = icons.get(src["source_type"], "📄")
            wc = len(src["content"].split())
            checked = c1.checkbox(f"{ic} {src['name']} ({wc:,}w)", value=src["selected"], key=f"chk_{src['id']}")
            if checked != src["selected"]:
                db.set_source_selected(src["id"], checked)
                st.rerun()
            if c2.button("✕", key=f"del_{src['id']}", help="Remove source"):
                db.delete_source(src["id"])
                refresh_overview(db.list_sources(nb_id))
                st.rerun()

        with st.expander("🔍 Inspect Source Text"):
            pick = st.selectbox("Select source", [s["name"] for s in all_sources])
            target = next(s for s in all_sources if s["name"] == pick)
            st.text_area("Extracted Content", value=target["content"], height=180, disabled=True)
    else:
        st.info("No sources yet. Use the **Upload Sources** panel on the right to add PDFs, Videos, YouTube links, or text.")


# ==================== TOP HEADER BAR ====================
top1, top2, top3, top4 = st.columns([0.46, 0.22, 0.16, 0.16])
new_title = top1.text_input("Notebook Title", value=active_nb["title"], label_visibility="collapsed")
if new_title != active_nb["title"]:
    db.rename_notebook(nb_id, new_title)
    st.rerun()

mode_text = (
    f"⚡ Groq • {st.session_state.groq_model.split('/')[-1]}"
    if (st.session_state.provider == "Groq API" and st.session_state.groq_api_key.strip())
    else ("🦙 Ollama Local" if st.session_state.provider == "Ollama (Local LLM)" else "🆓 Free Local Mode")
)
top2.markdown(f"<div style='padding-top:0.35rem;text-align:right;'><span class='mode-badge'>{mode_text}</span></div>", unsafe_allow_html=True)

if top3.button("➕ Add Sources", use_container_width=True, type="primary"):
    st.session_state.show_upload_center = not st.session_state.show_upload_center
    st.rerun()

top4.download_button(
    "📥 Export .md",
    data=export_full_notebook_md(),
    file_name=f"{active_nb['title'].lower().replace(' ', '_')}.md",
    mime="text/markdown",
    use_container_width=True,
)

# ==================== PROMINENT UPLOAD CENTER (AUTO-OPEN WHEN EMPTY) ====================
if st.session_state.show_upload_center or len(all_sources) == 0:
    st.markdown('<div class="hero-upload">', unsafe_allow_html=True)
    uh1, uh2 = st.columns([0.88, 0.12])
    uh1.markdown("### 📤 Add Sources to Your Notebook")
    if len(all_sources) > 0 and uh2.button("✕ Close", use_container_width=True):
        st.session_state.show_upload_center = False
        st.rerun()

    up_t1, up_t2, up_t3, up_t4 = st.tabs(["📄 Documents (PDF/DOCX/TXT)", "🎬 Video & Audio (MP4/MP3)", "🌐 Website / YouTube", "📋 Paste Text"])

    with up_t1:
        doc_files = st.file_uploader(
            "Drag & drop PDF, DOCX, TXT, Markdown, CSV, JSON, or code files",
            type=["pdf", "docx", "txt", "md", "csv", "json", "py", "html", "cpp"],
            accept_multiple_files=True,
            key="main_doc_uploader",
        )
        if doc_files and st.button("Import Selected Documents", type="primary"):
            existing = {s["name"] for s in all_sources}
            added = False
            for f in doc_files:
                if f.name in existing:
                    continue
                try:
                    with st.spinner(f"Extracting {f.name}..."):
                        name, text, stype = extract_text_from_file(f, st.session_state.groq_api_key)
                    if text.strip():
                        db.add_source(nb_id, name, text, stype)
                        added = True
                except Exception as e:
                    st.error(f"{f.name}: {e}")
            if added:
                st.session_state.show_upload_center = False
                refresh_overview(db.list_sources(nb_id))
                st.rerun()

    with up_t2:
        st.caption("Upload MP4, WebM, MP3, WAV, or M4A files (up to 25MB). Transcribed automatically via Groq Whisper Large V3 Turbo.")
        media_files = st.file_uploader(
            "Drag & drop Video or Audio files",
            type=["mp4", "webm", "mpeg", "mp3", "wav", "m4a", "ogg", "flac"],
            accept_multiple_files=True,
            key="main_media_uploader",
        )
        if media_files and st.button("Transcribe & Import Media", type="primary"):
            added = False
            for f in media_files:
                try:
                    with st.spinner(f"Transcribing {f.name} with Whisper..."):
                        name, text, stype = extract_text_from_file(f, st.session_state.groq_api_key)
                    if text.strip():
                        db.add_source(nb_id, name, text, stype)
                        added = True
                except Exception as e:
                    st.error(f"{f.name}: {e}")
            if added:
                st.session_state.show_upload_center = False
                refresh_overview(db.list_sources(nb_id))
                st.rerun()

    with up_t3:
        url_in = st.text_input("Paste any Website Article or YouTube Video URL", placeholder="https://www.youtube.com/watch?v=...")
        if st.button("Import URL / YouTube Transcript", type="primary"):
            if url_in.strip():
                try:
                    with st.spinner("Fetching transcript / webpage..."):
                        name, text, stype = extract_text_from_url(url_in)
                        db.add_source(nb_id, name, text, stype)
                    st.session_state.show_upload_center = False
                    refresh_overview(db.list_sources(nb_id))
                    st.rerun()
                except Exception as e:
                    st.error(f"Import failed: {e}")

    with up_t4:
        p_title = st.text_input("Title", placeholder="e.g., Chapter 4 Lecture Notes")
        p_body = st.text_area("Paste your text here", height=130)
        if st.button("Save Pasted Text as Source", type="primary"):
            if p_body.strip():
                db.add_source(nb_id, p_title.strip() or f"Pasted Note #{len(all_sources) + 1}", p_body.strip(), "paste")
                st.session_state.show_upload_center = False
                refresh_overview(db.list_sources(nb_id))
                st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

# ==================== MAIN 2-PANE WORKSPACE: CHAT + STUDIO ====================
chat_col, studio_col = st.columns([1.32, 1.0], gap="large")

# -------------------- LEFT/CENTER PANE: NOTEBOOK GUIDE & GROUNDED CHAT --------------------
with chat_col:
    ch1, ch2, ch3 = st.columns([0.52, 0.25, 0.23])
    ch1.subheader("💬 Grounded Chat")
    if ch2.button("🔄 Refresh Guide", use_container_width=True):
        refresh_overview(all_sources)
        st.rerun()
    if ch3.button("🧹 Clear Chat", use_container_width=True):
        db.clear_messages(nb_id)
        st.rerun()

    overview = active_nb.get("overview")
    if overview:
        pills = "".join(f'<span class="topic-pill">{t}</span>' for t in overview.get("topics", []))
        st.markdown(
            f"""<div class="overview-card">
            <strong>✨ Notebook Guide</strong> • {len(selected_sources)} active source{"s" if len(selected_sources) != 1 else ""}
            <div style="margin-top:0.45rem;line-height:1.55;">{overview.get("summary", "")}</div>
            <div>{pills}</div>
            </div>""",
            unsafe_allow_html=True,
        )
        qs = overview.get("questions", [])
        if qs:
            st.caption("Suggested questions:")
            for q_idx, q in enumerate(qs):
                if st.button(f"💡 {q}", key=f"sq_{nb_id}_{q_idx}"):
                    st.session_state.pending_prompt = q
                    st.rerun()

    messages = db.list_messages(nb_id)
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if st.button("📌 Pin to Notes", key=f"pin_{msg['id']}"):
                    db.add_note(nb_id, f"Pinned Answer #{msg['id']}", msg["content"], "Chat Note")
                    st.toast("Pinned to Studio Notes!")
                    st.rerun()

    user_prompt = st.chat_input("Ask anything about your selected sources...")
    if st.session_state.pending_prompt:
        user_prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if user_prompt:
        db.add_message(nb_id, "user", user_prompt)
        with st.chat_message("user"):
            st.markdown(user_prompt)
        with st.chat_message("assistant"):
            with st.spinner("Grounding answer in your sources..."):
                try:
                    reply = ask_grounded_question(
                        query=user_prompt,
                        sources=selected_sources,
                        chat_history=messages,
                        provider=st.session_state.provider,
                        api_key=st.session_state.groq_api_key,
                        model=active_model_name(),
                        ollama_url=st.session_state.ollama_url,
                        persona=st.session_state.persona,
                        length_pref=st.session_state.length_pref,
                    )
                except Exception as e:
                    reply = f"❌ Error: {e}"
            st.markdown(reply)
        db.add_message(nb_id, "assistant", reply)
        st.rerun()


# -------------------- RIGHT PANE: TABBED STUDIO (VIDEO, AUDIO, GUIDES, QUIZ, NOTES) --------------------
with studio_col:
    st.subheader("🎛️ Studio")
    st_tab1, st_tab2, st_tab3, st_tab4 = st.tabs(["🎬 Video & Audio", "✨ Guides", "🃏 Study & Quiz", "📝 Notes"])

    # TAB 1: VIDEO OVERVIEW + AUDIO OVERVIEW
    with st_tab1:
        with st.container(border=True):
            st.markdown("#### 🎬 Video Overview (Narrated HD MP4)")
            st.caption("Turns your sources into a narrated HD explainer video — works with or without an API key!")
            v_col1, v_col2 = st.columns([0.65, 0.35])
            v_focus = v_col1.text_input("Video focus (optional)", placeholder="e.g., Key concepts for beginners", key="v_focus")
            v_style = v_col2.selectbox("Format", ["Explainer", "Short"], key="v_style")

            if st.button("🎬 Generate Video Overview (.mp4)", use_container_width=True, type="primary"):
                if not selected_sources:
                    st.warning("Select at least one source first.")
                else:
                    try:
                        with st.spinner("Rendering HD slides, neural narration & compiling MP4..."):
                            v_path, v_script = generate_video_overview(
                                sources=selected_sources,
                                focus_topic=v_focus,
                                style=v_style,
                                provider=st.session_state.provider,
                                api_key=st.session_state.groq_api_key,
                                model=active_model_name(),
                                ollama_url=st.session_state.ollama_url,
                            )
                            st.session_state.video_path = v_path
                            st.session_state.video_transcript = v_script
                    except Exception as e:
                        st.error(f"Video Overview failed: {e}")

            if st.session_state.video_path and os.path.exists(st.session_state.video_path):
                st.video(st.session_state.video_path)
                with open(st.session_state.video_path, "rb") as vf:
                    st.download_button("⬇️ Download Video (.mp4)", data=vf, file_name="video_overview.mp4", mime="video/mp4", use_container_width=True)
                with st.expander("View Video Script"):
                    st.markdown(st.session_state.video_transcript)

        with st.container(border=True):
            st.markdown("#### 🎧 Audio Overview (2-Host Podcast)")
            st.caption("Two AI hosts (Alex & Maya) discuss your active sources.")
            a_focus = st.text_input("Podcast focus (optional)", placeholder="e.g., Debate the main conclusions", key="a_focus")
            if st.button("🎙️ Generate Audio Podcast (.mp3)", use_container_width=True):
                if not selected_sources:
                    st.warning("Select at least one source first.")
                else:
                    try:
                        with st.spinner("Generating 2-host script & neural voices..."):
                            a_path, a_script = generate_audio_overview(
                                sources=selected_sources,
                                focus_topic=a_focus,
                                provider=st.session_state.provider,
                                api_key=st.session_state.groq_api_key,
                                model=active_model_name(),
                                ollama_url=st.session_state.ollama_url,
                            )
                            st.session_state.audio_path = a_path
                            st.session_state.audio_transcript = a_script
                    except Exception as e:
                        st.error(f"Audio Overview failed: {e}")

            if st.session_state.audio_path and os.path.exists(st.session_state.audio_path):
                st.audio(st.session_state.audio_path, format="audio/mp3")
                with open(st.session_state.audio_path, "rb") as af:
                    st.download_button("⬇️ Download Podcast (.mp3)", data=af, file_name="audio_overview.mp3", mime="audio/mp3", use_container_width=True)
                with st.expander("View Podcast Transcript"):
                    st.markdown(st.session_state.audio_transcript)

    # TAB 2: STUDIO GUIDES (STUDY GUIDE, BRIEFING, FAQ, TIMELINE, MIND MAP, DATA TABLE)
    with st_tab2:
        st.caption("One-click structured reports saved directly into your Notes tab.")
        g1, g2 = st.columns(2)
        choice = None
        if g1.button("📚 Study Guide", use_container_width=True):
            choice = "Study Guide"
        if g2.button("📋 Briefing Doc", use_container_width=True):
            choice = "Briefing Doc"
        if g1.button("❓ FAQ", use_container_width=True):
            choice = "FAQ"
        if g2.button("⏳ Timeline", use_container_width=True):
            choice = "Timeline"
        if g1.button("🧠 Mind Map", use_container_width=True):
            choice = "Mind Map"
        if g2.button("📊 Data Table", use_container_width=True):
            choice = "Data Table"

        if choice:
            if not selected_sources:
                st.warning("Select at least one source first.")
            else:
                try:
                    with st.spinner(f"Generating {choice}..."):
                        art = generate_studio_artifact(
                            choice, selected_sources, st.session_state.provider, st.session_state.groq_api_key, active_model_name(), st.session_state.ollama_url
                        )
                        db.add_note(nb_id, choice, art, choice)
                        st.success(f"{choice} created! View it below or in the Notes tab.")
                        st.markdown(art)
                except Exception as e:
                    st.error(f"Failed: {e}")

    # TAB 3: INTERACTIVE FLASHCARDS + GRADED QUIZ
    with st_tab3:
        sq1, sq2 = st.columns(2)
        if sq1.button("🃏 Generate Flashcards", use_container_width=True, type="primary"):
            if not selected_sources:
                st.warning("Select at least one source first.")
            else:
                with st.spinner("Building flashcards..."):
                    st.session_state.flashcards = generate_flashcards(
                        selected_sources, st.session_state.provider, st.session_state.groq_api_key, active_model_name(), st.session_state.ollama_url
                    )
                    st.session_state.fc_index = 0
                    st.session_state.fc_show_answer = False

        if sq2.button("📝 Generate MCQ Quiz", use_container_width=True):
            if not selected_sources:
                st.warning("Select at least one source first.")
            else:
                with st.spinner("Building quiz..."):
                    st.session_state.quiz = generate_quiz(
                        selected_sources, st.session_state.provider, st.session_state.groq_api_key, active_model_name(), st.session_state.ollama_url
                    )
                    st.session_state.quiz_submitted = False

        if st.session_state.flashcards:
            cards = st.session_state.flashcards
            idx = st.session_state.fc_index % len(cards)
            card = cards[idx]
            st.markdown(f"**Flashcard {idx + 1} of {len(cards)}**")
            st.markdown(f'<div class="flashcard-box"><strong>Q:</strong> {card["question"]}</div>', unsafe_allow_html=True)
            if st.session_state.fc_show_answer:
                st.info(f"**A:** {card['answer']}")
            f1, f2, f3 = st.columns(3)
            if f1.button("⬅️ Prev", use_container_width=True):
                st.session_state.fc_index = (idx - 1) % len(cards)
                st.session_state.fc_show_answer = False
                st.rerun()
            if f2.button("👁️ Flip", use_container_width=True):
                st.session_state.fc_show_answer = not st.session_state.fc_show_answer
                st.rerun()
            if f3.button("Next ➡️", use_container_width=True):
                st.session_state.fc_index = (idx + 1) % len(cards)
                st.session_state.fc_show_answer = False
                st.rerun()

        if st.session_state.quiz:
            st.divider()
            st.markdown("#### 📝 Interactive Knowledge Check")
            score = 0
            for qi, qitem in enumerate(st.session_state.quiz):
                ans_choice = st.radio(f"Q{qi + 1}. {qitem['question']}", qitem["options"], key=f"qz_{nb_id}_{qi}", index=None)
                if st.session_state.quiz_submitted:
                    if ans_choice == qitem["answer"]:
                        score += 1
                        st.success(f"Correct! {qitem.get('explanation', '')}")
                    else:
                        st.error(f"Correct answer: **{qitem['answer']}** — {qitem.get('explanation', '')}")
            if st.button("✅ Check Answers", use_container_width=True):
                st.session_state.quiz_submitted = True
                st.rerun()
            if st.session_state.quiz_submitted:
                st.metric("Your Score", f"{score} / {len(st.session_state.quiz)}")

    # TAB 4: SAVED NOTES & ARTIFACTS
    with st_tab4:
        notes = db.list_notes(nb_id)
        if st.button("+ New Blank Note", use_container_width=True):
            db.add_note(nb_id, f"Note #{len(notes) + 1}", "", "Note")
            st.rerun()
        if not notes:
            st.caption("Pinned chat answers and generated Studio guides appear here.")
        for n_idx, note in enumerate(notes):
            with st.expander(note["title"], expanded=(n_idx == 0)):
                nt = st.text_input("Title", value=note["title"], key=f"nt_{note['id']}")
                nb_body = st.text_area("Content", value=note["content"], height=180, key=f"nb_{note['id']}")
                if nt != note["title"] or nb_body != note["content"]:
                    db.update_note(note["id"], nt, nb_body)
                b1, b2, b3 = st.columns(3)
                b1.download_button("⬇️ .md", data=f"# {nt}\n\n{nb_body}", file_name=f"{nt.lower().replace(' ', '_')}.md", mime="text/markdown", key=f"dl_{note['id']}", use_container_width=True)
                if b2.button("📥 To Source", key=f"ts_{note['id']}", use_container_width=True):
                    if nb_body.strip():
                        db.add_source(nb_id, f"Note: {nt}", nb_body, "note")
                        refresh_overview(db.list_sources(nb_id))
                        st.toast("Converted note into a Source!")
                        st.rerun()
                if b3.button("🗑️ Delete", key=f"dn_{note['id']}", use_container_width=True):
                    db.delete_note(note["id"])
                    st.rerun()
