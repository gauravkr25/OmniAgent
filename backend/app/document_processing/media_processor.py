"""Multi-format document & media extraction: PDF, Markdown, Text, Video, and Audio."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import httpx

from app.core.config import Settings
from app.document_processing.pdf_processor import (
    ExtractedDocument,
    PDFValidationError,
    PageText,
    clean_text,
    extract_pdf,
)

logger = logging.getLogger(__name__)

DocumentValidationError = PDFValidationError

PDF_EXTENSIONS = {".pdf"}
TEXT_EXTENSIONS = {".md", ".markdown", ".txt", ".rst", ".csv", ".json"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}

SUPPORTED_EXTENSIONS = PDF_EXTENSIONS | TEXT_EXTENSIONS | VIDEO_EXTENSIONS | AUDIO_EXTENSIONS

MEDIA_TYPE_MAP = {
    ".pdf": "application/pdf",
    ".md": "text/markdown; charset=utf-8",
    ".markdown": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".rst": "text/plain; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
}


def get_extension(filename: str) -> str:
    return Path(filename or "").suffix.lower()


def is_supported_file(filename: str) -> bool:
    return get_extension(filename) in SUPPORTED_EXTENSIONS


def get_file_category(filename: str) -> str:
    ext = get_extension(filename)
    if ext in PDF_EXTENSIONS:
        return "pdf"
    if ext in TEXT_EXTENSIONS:
        return "markdown" if ext in {".md", ".markdown"} else "text"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    return "unknown"


def get_media_type(filename: str) -> str:
    ext = get_extension(filename)
    if ext in MEDIA_TYPE_MAP:
        return MEDIA_TYPE_MAP[ext]
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def _extract_frontmatter_and_body(text: str) -> tuple[dict[str, str], str]:
    meta: dict[str, str] = {}
    m = re.match(r"^\s*---\s*\n(.*?)\n---\s*\n", text, flags=re.DOTALL)
    if not m:
        return meta, text
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta, text[m.end():]


def extract_text_or_markdown(data: bytes, filename: str, max_mb: int = 25) -> ExtractedDocument:
    if not data:
        raise DocumentValidationError("Empty file.")
    if len(data) > max_mb * 1024 * 1024:
        raise DocumentValidationError(f"File exceeds maximum size of {max_mb} MB.")

    # Reject obvious binary payloads masquerading as text/markdown
    sample = data[:4096]
    if b"\x00" in sample:
        raise DocumentValidationError("Binary content detected. Please upload a valid UTF-8 text or Markdown file.")

    try:
        raw = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            raw = data.decode("latin-1")
        except UnicodeDecodeError as exc:
            raise DocumentValidationError("Unable to decode text file as UTF-8 or Latin-1.") from exc

    ext = get_extension(filename)
    if ext == ".json":
        try:
            parsed = json.loads(raw)
            raw = json.dumps(parsed, indent=2, ensure_ascii=False)
        except Exception:
            pass

    meta, body = _extract_frontmatter_and_body(raw)
    title = meta.get("title") or None
    authors: list[str] = []
    if meta.get("author"):
        authors = [a.strip() for a in re.split(r"[,;]", meta["author"]) if a.strip()]
    elif meta.get("authors"):
        authors = [a.strip() for a in re.split(r"[,;]", meta["authors"]) if a.strip()]

    year: int | None = None
    for key in ("year", "date"):
        if meta.get(key):
            ym = re.search(r"(19\d{2}|20\d{2})", meta[key])
            if ym:
                year = int(ym.group(1))
                break

    # Extract Markdown H1/H2 title if frontmatter had none
    if not title:
        hm = re.search(r"^\s*#\s+(.+)$", body, flags=re.MULTILINE)
        if hm:
            title = hm.group(1).strip().strip("#").strip()

    cleaned_body = clean_text(body)
    if not cleaned_body:
        raise DocumentValidationError("No readable text found in uploaded file.")

    if not title:
        first_line = cleaned_body.splitlines()[0].strip("# ").strip()
        if 4 <= len(first_line) <= 160:
            title = first_line
        else:
            title = Path(filename).stem.replace("_", " ").replace("-", " ").strip() or filename

    # Split Markdown into logical heading-based sections (treated as pages for clean citations)
    pages: list[PageText] = []
    if ext in {".md", ".markdown"}:
        raw_sections = re.split(r"(?m)(?=^#{1,2}\s+\S)", body)
        sections = [clean_text(sec) for sec in raw_sections if clean_text(sec)]
        if len(sections) > 1:
            for idx, sec in enumerate(sections, start=1):
                pages.append(PageText(page_number=idx, text=sec))

    # Fallback: split long plain text / single-section markdown into ~2500-char logical pages
    if not pages:
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned_body) if p.strip()]
        buf: list[str] = []
        buf_len = 0
        page_num = 1
        for para in paragraphs:
            if buf and buf_len + len(para) > 2500:
                pages.append(PageText(page_number=page_num, text="\n\n".join(buf)))
                page_num += 1
                buf, buf_len = [], 0
            buf.append(para)
            buf_len += len(para) + 2
        if buf:
            pages.append(PageText(page_number=page_num, text="\n\n".join(buf)))

    return ExtractedDocument(
        title=title,
        authors=authors,
        publication_year=year,
        page_count=max(1, len(pages)),
        pages=pages,
    )


def _format_ts(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _probe_media(media_path: Path) -> dict:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise DocumentValidationError("ffprobe is not installed on the server; video/audio processing is unavailable.")
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise DocumentValidationError("Invalid or corrupted video/audio file.")
    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise DocumentValidationError("Unable to read media metadata.") from exc
    if not info.get("streams"):
        raise DocumentValidationError("Media file contains no valid audio or video streams.")
    return info


def _extract_audio_and_subtitles(media_path: Path, work_dir: Path, probe_info: dict) -> tuple[Path | None, str]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise DocumentValidationError("ffmpeg is not installed on the server; video/audio processing is unavailable.")

    streams = probe_info.get("streams") or []
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    has_subs = any(s.get("codec_type") == "subtitle" for s in streams)

    subtitle_text = ""
    if has_subs:
        srt_path = work_dir / "subs.srt"
        sub_proc = subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(media_path), "-map", "0:s:0", str(srt_path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if sub_proc.returncode == 0 and srt_path.is_file():
            raw_srt = srt_path.read_text(encoding="utf-8", errors="ignore")
            # Strip SRT sequence numbers and convert timestamp lines cleanly
            lines = []
            for ln in raw_srt.splitlines():
                s = ln.strip()
                if not s or s.isdigit():
                    continue
                if "-->" in s:
                    lines.append(f"[{s.split('-->')[0].strip().split(',')[0]}]")
                else:
                    lines.append(re.sub(r"<[^>]+>", "", s))
            subtitle_text = clean_text(" ".join(lines))

    audio_path: Path | None = None
    if has_audio:
        audio_path = work_dir / "audio.mp3"
        # Compact 16kHz mono 32kbps MP3 (~240 KB/min; stays well under 25MB API limit even for 90-min videos)
        aud_proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(media_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "32k",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if aud_proc.returncode != 0 or not audio_path.is_file() or audio_path.stat().st_size == 0:
            audio_path = None

    return audio_path, subtitle_text


async def _transcribe_via_whisper_endpoint(
    audio_path: Path,
    api_key: str,
    base_url: str,
    model: str,
) -> list[tuple[float, float, str]]:
    url = f"{base_url.rstrip('/')}/audio/transcriptions"
    audio_bytes = audio_path.read_bytes()
    headers = {"Authorization": f"Bearer {api_key}"}
    files = {"file": ("audio.mp3", audio_bytes, "audio/mpeg")}
    data = {
        "model": model,
        "response_format": "verbose_json",
        "temperature": "0",
    }
    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(url, headers=headers, files=files, data=data)
        resp.raise_for_status()
        payload = resp.json()

    segments_out: list[tuple[float, float, str]] = []
    for seg in payload.get("segments") or []:
        txt = clean_text(str(seg.get("text") or ""))
        if txt:
            segments_out.append((float(seg.get("start") or 0.0), float(seg.get("end") or 0.0), txt))
    if not segments_out:
        full_txt = clean_text(str(payload.get("text") or ""))
        if full_txt:
            segments_out.append((0.0, 0.0, full_txt))
    return segments_out


async def _transcribe_via_gemini(audio_path: Path, api_key: str, model: str) -> list[tuple[float, float, str]]:
    """Fallback audio transcription using Gemini native multimodal API."""
    audio_b64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
    clean_model = model.split("/")[-1]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": (
                            "Transcribe this audio accurately verbatim. "
                            "Include approximate timestamps like [MM:SS] at paragraph breaks. "
                            "Return only the transcript."
                        )
                    },
                    {"inline_data": {"mime_type": "audio/mp3", "data": audio_b64}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.0},
    }
    async with httpx.AsyncClient(timeout=180.0) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        body = resp.json()

    candidates = body.get("candidates") or []
    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
    text = clean_text("\n".join(str(p.get("text") or "") for p in parts))
    return [(0.0, 0.0, text)] if text else []


async def transcribe_audio_file(audio_path: Path, settings: Settings) -> list[tuple[float, float, str]]:
    """Transcribe extracted audio using Groq Whisper -> OpenAI Whisper -> Gemini fallback."""
    errors: list[str] = []

    if settings.groq_api_key:
        try:
            segs = await _transcribe_via_whisper_endpoint(
                audio_path=audio_path,
                api_key=settings.groq_api_key,
                base_url=settings.groq_base_url,
                model=settings.groq_whisper_model,
            )
            if segs:
                return segs
        except Exception as exc:
            logger.warning("Groq Whisper transcription failed: %s", exc)
            errors.append(f"Groq Whisper: {exc}")

    if settings.llm_api_key and "openai.com" in (settings.llm_base_url or ""):
        try:
            segs = await _transcribe_via_whisper_endpoint(
                audio_path=audio_path,
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                model="whisper-1",
            )
            if segs:
                return segs
        except Exception as exc:
            logger.warning("OpenAI Whisper transcription failed: %s", exc)
            errors.append(f"OpenAI Whisper: {exc}")

    if settings.gemini_api_key:
        try:
            segs = await _transcribe_via_gemini(
                audio_path=audio_path,
                api_key=settings.gemini_api_key,
                model=settings.gemini_model,
            )
            if segs:
                return segs
        except Exception as exc:
            logger.warning("Gemini audio transcription failed: %s", exc)
            errors.append(f"Gemini Audio: {exc}")

    if errors:
        logger.error("All audio transcription providers failed: %s", " | ".join(errors))
    return []


async def extract_media_document(
    data: bytes,
    filename: str,
    settings: Settings,
) -> ExtractedDocument:
    if not data:
        raise DocumentValidationError("Empty media file.")
    max_mb = settings.max_media_upload_mb
    if len(data) > max_mb * 1024 * 1024:
        raise DocumentValidationError(f"Media file exceeds maximum size of {max_mb} MB.")

    ext = get_extension(filename) or ".mp4"
    with tempfile.TemporaryDirectory(prefix="omni_media_") as tmp:
        work_dir = Path(tmp)
        media_path = work_dir / f"input{ext}"
        media_path.write_bytes(data)

        probe_info = await asyncio.to_thread(_probe_media, media_path)
        fmt = probe_info.get("format") or {}
        tags = {k.lower(): str(v) for k, v in (fmt.get("tags") or {}).items()}
        duration_sec = float(fmt.get("duration") or 0.0)

        streams = probe_info.get("streams") or []
        vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
        astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

        title = (tags.get("title") or "").strip() or (
            Path(filename).stem.replace("_", " ").replace("-", " ").strip() or filename
        )
        artist = (tags.get("artist") or tags.get("author") or "").strip()
        authors = [a.strip() for a in re.split(r"[,;]", artist) if a.strip()] if artist else []
        year = None
        for yk in ("date", "creation_time"):
            if tags.get(yk):
                ym = re.search(r"(19\d{2}|20\d{2})", tags[yk])
                if ym:
                    year = int(ym.group(1))
                    break

        audio_path, subtitle_text = await asyncio.to_thread(
            _extract_audio_and_subtitles, media_path, work_dir, probe_info
        )

        segments: list[tuple[float, float, str]] = []
        if audio_path is not None:
            segments = await transcribe_audio_file(audio_path, settings)

        # Build metadata header for provenance
        meta_parts = [f"Media File: {filename}", f"Duration: {_format_ts(duration_sec)}"]
        if vstream:
            w, h = vstream.get("width"), vstream.get("height")
            vcodec = vstream.get("codec_name")
            if w and h:
                meta_parts.append(f"Video: {w}x{h} ({vcodec or 'video'})")
        if astream:
            meta_parts.append(f"Audio: {astream.get('codec_name') or 'audio'} {astream.get('sample_rate') or ''}Hz")
        media_header = " | ".join(meta_parts)

        pages: list[PageText] = []
        if segments:
            # Group timestamped speech segments into 60-second logical chapters/pages
            chapters: dict[int, list[str]] = {}
            for start_s, end_s, seg_text in segments:
                chap = int(start_s // 60) + 1
                ts_prefix = f"[{_format_ts(start_s)}] " if (start_s > 0 or end_s > 0) else ""
                chapters.setdefault(chap, []).append(f"{ts_prefix}{seg_text}")
            for chap_num in sorted(chapters.keys()):
                body_txt = "\n".join(chapters[chap_num])
                if chap_num == 1:
                    body_txt = f"{media_header}\n\nTranscript:\n{body_txt}"
                pages.append(PageText(page_number=chap_num, text=clean_text(body_txt)))
        elif subtitle_text:
            pages.append(
                PageText(page_number=1, text=clean_text(f"{media_header}\n\nSubtitles:\n{subtitle_text}"))
            )
        else:
            if not astream:
                raise DocumentValidationError(
                    "Video has no audio or subtitle track to transcribe. Upload a video with spoken audio or subtitles."
                )
            raise DocumentValidationError(
                "Could not transcribe audio track. Verify GROQ_API_KEY or GEMINI_API_KEY is configured and reachable."
            )

        return ExtractedDocument(
            title=title,
            authors=authors,
            publication_year=year,
            page_count=max(1, len(pages)),
            pages=pages,
        )


async def extract_any_document(data: bytes, filename: str, settings: Settings) -> ExtractedDocument:
    ext = get_extension(filename)
    if ext in PDF_EXTENSIONS:
        return extract_pdf(data, max_mb=settings.max_upload_mb, max_pages=settings.max_pdf_pages)
    if ext in TEXT_EXTENSIONS:
        return extract_text_or_markdown(data, filename=filename, max_mb=settings.max_upload_mb)
    if ext in VIDEO_EXTENSIONS or ext in AUDIO_EXTENSIONS:
        return await extract_media_document(data, filename=filename, settings=settings)
    allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    raise DocumentValidationError(f"Unsupported file format '{ext or 'none'}'. Supported formats: {allowed}")
