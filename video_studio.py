import asyncio
import os
import tempfile
import textwrap
from typing import Dict, List, Tuple

import edge_tts
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_slide_image(slide: Dict, slide_num: int, total_slides: int, output_path: str) -> str:
    """Renders a sleek 1280x720 NotebookLM dark-mode presentation slide."""
    W, H = 1280, 720
    img = Image.new("RGB", (W, H), color=(14, 17, 23))
    draw = ImageDraw.Draw(img)

    # Subtle top accent bar & card frame
    draw.rectangle([(0, 0), (W, 8)], fill=(138, 180, 248))
    draw.rounded_rectangle([(56, 56), (W - 56, H - 56)], radius=24, fill=(22, 27, 38), outline=(56, 68, 92), width=2)

    font_badge = _load_font(22)
    font_title = _load_font(46)
    font_body = _load_font(30)
    font_footer = _load_font(20)

    # Top pill badge
    draw.rounded_rectangle([(96, 92), (380, 134)], radius=18, fill=(32, 48, 78))
    draw.text((116, 100), f"VIDEO OVERVIEW  •  {slide_num}/{total_slides}", fill=(168, 199, 250), font=font_badge)

    # Title
    title_lines = textwrap.wrap(slide.get("title", "Key Insight"), width=34)[:2]
    y = 165
    for line in title_lines:
        draw.text((96, y), line, fill=(241, 243, 244), font=font_title)
        y += 58

    # Divider line
    draw.line([(96, y + 12), (W - 96, y + 12)], fill=(56, 68, 92), width=2)
    y += 42

    # Bullet points
    for bullet in slide.get("bullets", [])[:4]:
        wrapped = textwrap.wrap(str(bullet), width=56)[:3]
        for idx, line in enumerate(wrapped):
            prefix = "•  " if idx == 0 else "    "
            draw.text((104, y), prefix + line, fill=(210, 216, 226), font=font_body)
            y += 42
        y += 14

    # Footer citation
    src_label = slide.get("source", "NotebookLM Open Studio")
    draw.text((96, H - 102), f"Source: {src_label}", fill=(138, 180, 248), font=font_footer)

    img.save(output_path, "PNG")
    return output_path


async def _tts_to_file(text: str, voice: str, out_path: str) -> None:
    comm = edge_tts.Communicate(text, voice)
    await comm.save(out_path)


def build_video_overview_mp4(slides: List[Dict], voice: str = "en-US-AndrewNeural") -> Tuple[str, str]:
    """Compiles narrated HD slides into a downloadable MP4 video file."""
    from moviepy.editor import AudioFileClip, ImageClip, concatenate_videoclips

    temp_dir = tempfile.mkdtemp(prefix="nlm_video_")
    clips = []
    audio_clips = []
    transcript_parts = []

    try:
        for idx, slide in enumerate(slides, start=1):
            img_path = os.path.join(temp_dir, f"slide_{idx}.png")
            aud_path = os.path.join(temp_dir, f"slide_{idx}.mp3")
            render_slide_image(slide, idx, len(slides), img_path)

            narration = slide.get("narration", slide.get("title", "")).strip() or "Overview slide."
            transcript_parts.append(f"**Slide {idx} — {slide.get('title', '')}:** {narration}")

            try:
                asyncio.run(_tts_to_file(narration, voice, aud_path))
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop.run_until_complete(_tts_to_file(narration, voice, aud_path))
                loop.close()

            aud_clip = AudioFileClip(aud_path)
            audio_clips.append(aud_clip)
            img_clip = ImageClip(img_path).set_duration(aud_clip.duration + 0.4).set_audio(aud_clip)
            clips.append(img_clip)

        final_clip = concatenate_videoclips(clips, method="compose")
        out_mp4 = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        final_clip.write_videofile(
            out_mp4,
            fps=12,
            codec="libx264",
            audio_codec="aac",
            logger=None,
        )
        final_clip.close()
    finally:
        for c in clips:
            try:
                c.close()
            except Exception:
                pass
        for a in audio_clips:
            try:
                a.close()
            except Exception:
                pass

    return out_mp4, "\n\n".join(transcript_parts)
