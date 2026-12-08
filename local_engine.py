import math
import re
from collections import Counter
from typing import Dict, List, Tuple

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves", "also", "may", "might", "must", "one",
    "two", "using", "used", "use", "page",
}


def tokenize(text: str) -> List[str]:
    words = re.findall(r"[a-zA-Z0-9]{2,}", text.lower())
    return [w for w in words if w not in STOPWORDS]


def split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    raw = re.split(r"(?<=[.!?])\s+", cleaned)
    return [s.strip() for s in raw if len(s.strip()) >= 25]


def chunk_sources(sources: List[Dict[str, str]], chunk_size: int = 120, overlap: int = 25) -> List[Dict[str, str]]:
    chunks: List[Dict[str, str]] = []
    for src in sources:
        words = src["content"].split()
        if not words:
            continue
        step = max(1, chunk_size - overlap)
        for i in range(0, len(words), step):
            segment = " ".join(words[i : i + chunk_size]).strip()
            if segment:
                chunks.append({"source": src["name"], "text": segment})
            if i + chunk_size >= len(words):
                break
    return chunks


def retrieve_bm25(query: str, sources: List[Dict[str, str]], top_k: int = 6, chunk_size: int = 120) -> List[Dict[str, str]]:
    chunks = chunk_sources(sources, chunk_size=chunk_size, overlap=25)
    if not chunks:
        return []
    query_tokens = tokenize(query)
    if not query_tokens:
        return chunks[:top_k]

    tokenized_docs = [tokenize(c["text"]) for c in chunks]
    num_docs = len(tokenized_docs)
    avg_dl = sum(len(d) for d in tokenized_docs) / max(1, num_docs)

    doc_freq: Counter = Counter()
    for doc in tokenized_docs:
        for term in set(doc):
            doc_freq[term] += 1

    k1, b = 1.5, 0.75
    scored: List[Tuple[float, Dict[str, str]]] = []
    for idx, doc in enumerate(tokenized_docs):
        if not doc:
            continue
        tf = Counter(doc)
        dl = len(doc)
        score = 0.0
        for term in query_tokens:
            if term not in tf:
                continue
            df = doc_freq[term]
            idf = math.log(1 + (num_docs - df + 0.5) / (df + 0.5))
            freq = tf[term]
            score += idf * ((freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / max(1.0, avg_dl))))
        if score > 0:
            scored.append((score, chunks[idx]))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in scored[:top_k]]


def extract_top_keywords(sources: List[Dict[str, str]], top_n: int = 10) -> List[str]:
    counts: Counter = Counter()
    for src in sources:
        for tok in tokenize(src["content"]):
            if not tok.isdigit() and len(tok) > 3:
                counts[tok] += 1
    return [word for word, _ in counts.most_common(top_n)]


def extract_top_sentences(sources: List[Dict[str, str]], top_n: int = 8) -> List[Tuple[str, str]]:
    all_tokens = []
    sent_records: List[Tuple[str, str, List[str]]] = []
    for src in sources:
        for sent in split_sentences(src["content"]):
            toks = tokenize(sent)
            if len(toks) >= 5:
                all_tokens.extend(toks)
                sent_records.append((src["name"], sent, toks))
    if not sent_records:
        return []

    freq = Counter(all_tokens)
    max_freq = max(freq.values()) if freq else 1
    scored, seen = [], set()
    for src_name, sent, toks in sent_records:
        key = sent[:60].lower()
        if key in seen:
            continue
        seen.add(key)
        score = sum(freq[t] / max_freq for t in set(toks)) / (len(toks) ** 0.4)
        scored.append((score, src_name, sent))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [(src, sent) for _, src, sent in scored[:top_n]]


def local_notebook_overview(sources: List[Dict[str, str]]) -> Dict:
    if not sources:
        return {"summary": "Upload or select at least one source to generate your Notebook Guide.", "topics": [], "questions": []}
    top_sents = extract_top_sentences(sources, top_n=3)
    keywords = extract_top_keywords(sources, top_n=6)
    summary = " ".join(f"{sent} [{src}]" for src, sent in top_sents) if top_sents else f"Loaded {len(sources)} source(s)."
    questions = []
    if len(keywords) >= 1:
        questions.append(f"What do the sources explain about {keywords[0]}?")
    if len(keywords) >= 2:
        questions.append(f"How are {keywords[0]} and {keywords[1]} connected?")
    if len(keywords) >= 3:
        questions.append(f"What are the key findings regarding {keywords[2]}?")
    while len(questions) < 3:
        questions.append("What are the main takeaways across these sources?")
    return {"summary": summary, "topics": [k.title() for k in keywords[:5]], "questions": questions[:3]}


def local_grounded_qa(query: str, sources: List[Dict[str, str]]) -> str:
    if not sources:
        return "⚠️ No sources are selected. Upload a file or check a source in the left panel."
    hits = retrieve_bm25(query, sources, top_k=4, chunk_size=90)
    if not hits:
        return "The selected sources do not contain direct matches for this question. Try different keywords or enable Groq API Mode."
    lines = ["**Grounded Answer (Free Local Mode):**\n"]
    for hit in hits:
        excerpt = hit["text"].strip()
        if len(excerpt) > 350:
            excerpt = excerpt[:347].rsplit(" ", 1)[0] + "..."
        lines.append(f"- {excerpt} **[{hit['source']}]**")
    return "\n".join(lines)


def local_studio_artifact(artifact_type: str, sources: List[Dict[str, str]]) -> str:
    if not sources:
        return "⚠️ Select at least one source first."
    keywords = extract_top_keywords(sources, top_n=10)
    top_sents = extract_top_sentences(sources, top_n=8)

    if artifact_type == "Study Guide":
        lines = ["# 📚 Study Guide\n", "## 1. Key Concepts & Glossary"]
        for kw in keywords[:6]:
            hits = retrieve_bm25(kw, sources, top_k=1, chunk_size=60)
            ctx = hits[0]["text"][:200] + "..." if hits else "Covered in sources."
            src = hits[0]["source"] if hits else sources[0]["name"]
            lines.append(f"- **{kw.title()}**: {ctx} [{src}]")
        lines.append("\n## 2. Review Questions")
        for idx, kw in enumerate(keywords[:5], start=1):
            lines.append(f"{idx}. Explain the significance of **{kw}** according to the sources.")
        return "\n".join(lines)

    if artifact_type == "Briefing Doc":
        lines = ["# 📋 Executive Briefing\n", f"**Sources:** {', '.join(s['name'] for s in sources)}\n", "## Summary"]
        for src, sent in top_sents[:4]:
            lines.append(f"- {sent} [{src}]")
        lines.append("\n## Core Themes\n" + ", ".join(f"**{k.title()}**" for k in keywords[:8]))
        return "\n".join(lines)

    if artifact_type == "FAQ":
        lines = ["# ❓ Frequently Asked Questions\n"]
        for idx, kw in enumerate(keywords[:6], start=1):
            hits = retrieve_bm25(kw, sources, top_k=1, chunk_size=80)
            ans = hits[0]["text"][:280] if hits else "See source."
            src = hits[0]["source"] if hits else sources[0]["name"]
            lines.append(f"### Q{idx}: What do the sources say about {kw.title()}?\n{ans}... [{src}]\n")
        return "\n".join(lines)

    if artifact_type == "Timeline":
        pat = re.compile(r"\b(?:19\d{2}|20\d{2}|Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b", re.I)
        events = []
        for src in sources:
            for sent in split_sentences(src["content"]):
                m = pat.search(sent)
                if m:
                    events.append((m.group(0), sent, src["name"]))
        lines = ["# ⏳ Timeline\n"]
        if events:
            for marker, sent, sname in events[:12]:
                lines.append(f"- **{marker}** — {sent} [{sname}]")
        else:
            for idx, (src, sent) in enumerate(top_sents[:6], start=1):
                lines.append(f"- **Stage {idx}** — {sent} [{src}]")
        return "\n".join(lines)

    if artifact_type == "Mind Map":
        root = keywords[0].title() if keywords else "Notebook"
        lines = ["# 🧠 Concept Mind Map\n", "```text", f"📌 {root}"]
        for idx, src in enumerate(sources):
            skws = extract_top_keywords([src], top_n=3)
            br = "└──" if idx == len(sources) - 1 else "├──"
            lines.append(f"{br} 📄 {src['name']}")
            pref = "    " if idx == len(sources) - 1 else "│   "
            for k_idx, kw in enumerate(skws):
                sub = "└──" if k_idx == len(skws) - 1 else "├──"
                lines.append(f"{pref}{sub} {kw.title()}")
        lines.append("```")
        return "\n".join(lines)

    if artifact_type == "Data Table":
        lines = ["# 📊 Source Comparison Table\n", "| Source | Word Count | Top Keywords | Key Highlight |", "| :--- | :---: | :--- | :--- |"]
        for src in sources:
            wc = len(src["content"].split())
            kws = ", ".join(extract_top_keywords([src], top_n=3))
            sents = split_sentences(src["content"])
            hl = (sents[0][:110] + "...") if sents else src["content"][:110]
            hl = hl.replace("|", "-")
            lines.append(f"| {src['name']} | {wc:,} | {kws} | {hl} |")
        return "\n".join(lines)

    return "\n".join(f"- {sent} [{src}]" for src, sent in top_sents)


def local_flashcards(sources: List[Dict[str, str]]) -> List[Dict[str, str]]:
    keywords = extract_top_keywords(sources, top_n=8)
    cards = []
    for kw in keywords[:6]:
        hits = retrieve_bm25(kw, sources, top_k=1, chunk_size=75)
        if hits:
            cards.append({
                "question": f"What key insight is provided about '{kw.title()}'?",
                "answer": f"{hits[0]['text'][:260]}... [{hits[0]['source']}]",
            })
    return cards or [{"question": f"What is covered in {sources[0]['name']}?", "answer": sources[0]["content"][:260]}]


def local_quiz(sources: List[Dict[str, str]]) -> List[Dict]:
    keywords = extract_top_keywords(sources, top_n=8)
    quiz = []
    for idx, kw in enumerate(keywords[:4]):
        hits = retrieve_bm25(kw, sources, top_k=1, chunk_size=60)
        if not hits:
            continue
        snippet = hits[0]["text"][:140]
        distractors = [k.title() for k in keywords if k != kw][:3]
        while len(distractors) < 3:
            distractors.append(f"Concept {len(distractors) + 1}")
        options = [kw.title()] + distractors
        quiz.append({
            "question": f"Which key concept from [{hits[0]['source']}] matches this excerpt: \"{snippet}...\"?",
            "options": options,
            "answer": kw.title(),
            "explanation": f"Found directly in {hits[0]['source']}.",
        })
    return quiz


def local_podcast_script(sources: List[Dict[str, str]], focus_topic: str = "") -> List[Dict[str, str]]:
    top_sents = extract_top_sentences(sources, top_n=6)
    keywords = extract_top_keywords(sources, top_n=4)
    topic = focus_topic.strip() or (", ".join(keywords[:3]) or "your uploaded sources")
    dialogue = [
        {"speaker": "Alex", "text": f"Welcome to the Deep Dive! Today Maya and I are breaking down {len(sources)} sources on {topic}."},
        {"speaker": "Maya", "text": "There is a lot of great material here. Let's jump straight into the standout insights."},
    ]
    for idx, (src, sent) in enumerate(top_sents[:6]):
        sp = "Alex" if idx % 2 == 0 else "Maya"
        intro = f"From {src}, one major takeaway is: " if idx % 2 == 0 else f"Building on that in {src}: "
        dialogue.append({"speaker": sp, "text": intro + sent})
    dialogue.append({"speaker": "Alex", "text": "That wraps up our Deep Dive Audio Overview. Thanks for listening!"})
    return dialogue


def local_video_slides(sources: List[Dict[str, str]], focus_topic: str = "", style: str = "Explainer") -> List[Dict]:
    """Builds structured narrated slides for Video Overview without requiring an API key."""
    keywords = extract_top_keywords(sources, top_n=6)
    top_sents = extract_top_sentences(sources, top_n=8)
    title_topic = focus_topic.strip() or (", ".join(k.title() for k in keywords[:3]) or "Notebook Overview")

    slides = [
        {
            "title": title_topic[:55],
            "bullets": [f"Synthesized from {len(sources)} active source(s)", "Key Themes: " + ", ".join(k.title() for k in keywords[:4])],
            "narration": f"Welcome to your NotebookLM Video Overview on {title_topic}. We analyzed {len(sources)} sources to bring you the most important insights.",
            "source": "NotebookLM Studio",
        }
    ]
    max_body = 2 if style == "Short" else 4
    for idx, (src, sent) in enumerate(top_sents[:max_body], start=1):
        kw = keywords[idx - 1].title() if idx - 1 < len(keywords) else f"Key Insight {idx}"
        slides.append({
            "title": f"{idx}. {kw}",
            "bullets": [sent[:135] + ("..." if len(sent) > 135 else ""), f"Grounded in: {src}"],
            "narration": f"Point {idx} focuses on {kw}. According to {src}, {sent}",
            "source": src,
        })
    return slides
