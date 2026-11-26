"""PDF validation, text extraction (PyMuPDF + pdfplumber), cleaning, and semantic chunking."""
import io
import re
from dataclasses import dataclass, field

import fitz  # PyMuPDF
import pdfplumber

from app.rag.embeddings import cosine_similarity, local_embed_texts

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


class PDFValidationError(ValueError):
    """Raised when an uploaded or downloaded PDF is invalid or unsafe."""


@dataclass
class PageText:
    page_number: int
    text: str


@dataclass
class TextChunk:
    chunk_index: int
    page_number: int
    text: str


@dataclass
class ExtractedDocument:
    title: str | None = None
    authors: list[str] = field(default_factory=list)
    publication_year: int | None = None
    page_count: int = 0
    pages: list[PageText] = field(default_factory=list)


def validate_pdf_bytes(data: bytes, max_mb: int = 25) -> None:
    if not data:
        raise PDFValidationError("Empty file.")
    if len(data) > max_mb * 1024 * 1024:
        raise PDFValidationError(f"File exceeds maximum size of {max_mb} MB.")
    if not data[:1024].lstrip().startswith(b"%PDF-"):
        raise PDFValidationError("Invalid PDF signature. Only valid PDF files are accepted.")


def clean_text(raw: str) -> str:
    if not raw:
        return ""
    text = raw.replace("\x00", "")
    # Join words broken across lines with a hyphen
    text = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_year(raw_date: str | None) -> int | None:
    if not raw_date:
        return None
    m = re.search(r"(19\d{2}|20\d{2})", raw_date)
    return int(m.group(1)) if m else None


def extract_pdf(data: bytes, max_mb: int = 25, max_pages: int = 400) -> ExtractedDocument:
    validate_pdf_bytes(data, max_mb=max_mb)
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise PDFValidationError(f"Failed to parse PDF: {exc}") from exc

    try:
        if doc.is_encrypted:
            raise PDFValidationError("Encrypted PDFs are not supported.")
        if doc.page_count == 0:
            raise PDFValidationError("PDF contains no pages.")
        if doc.page_count > max_pages:
            raise PDFValidationError(f"PDF exceeds maximum allowed {max_pages} pages.")

        meta = doc.metadata or {}
        title = (meta.get("title") or "").strip() or None
        raw_author = (meta.get("author") or "").strip()
        authors = [a.strip() for a in re.split(r"[,;]", raw_author) if a.strip()] if raw_author else []
        year = _parse_year(meta.get("creationDate") or meta.get("modDate"))

        pages: list[PageText] = []
        empty_page_nums: list[int] = []
        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            txt = clean_text(page.get_text("text"))
            if not txt:
                empty_page_nums.append(idx + 1)
            pages.append(PageText(page_number=idx + 1, text=txt))

        # Fallback to pdfplumber for pages where PyMuPDF yielded no text (e.g., table-heavy pages)
        if empty_page_nums:
            try:
                with pdfplumber.open(io.BytesIO(data)) as plumber_pdf:
                    for pnum in empty_page_nums:
                        if 1 <= pnum <= len(plumber_pdf.pages):
                            ptxt = clean_text(plumber_pdf.pages[pnum - 1].extract_text() or "")
                            if ptxt:
                                pages[pnum - 1].text = ptxt
            except Exception:
                pass

        non_empty = [p for p in pages if p.text]
        if not title and non_empty:
            first_line = non_empty[0].text.splitlines()[0].strip()
            if 6 <= len(first_line) <= 180:
                title = first_line

        return ExtractedDocument(
            title=title,
            authors=authors,
            publication_year=year,
            page_count=doc.page_count,
            pages=non_empty,
        )
    finally:
        doc.close()


def semantic_chunk_pages(
    pages: list[PageText],
    target_chars: int = 900,
    max_chars: int = 1350,
    overlap_chars: int = 150,
    use_semantic_boundaries: bool = True,
    similarity_threshold: float = 0.12,
) -> list[TextChunk]:
    """Chunk extracted pages while preserving page numbers and semantic boundaries."""
    chunks: list[TextChunk] = []
    chunk_idx = 0

    page_sentences: list[tuple[int, list[str]]] = []
    total_sentences = 0
    for page in pages:
        if not page.text:
            continue
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", page.text) if p.strip()]
        sentences: list[str] = []
        for para in paragraphs:
            for part in SENTENCE_SPLIT_RE.split(para.replace("\n", " ")):
                s = part.strip()
                if s:
                    sentences.append(s)
        if sentences:
            page_sentences.append((page.page_number, sentences))
            total_sentences += len(sentences)

    # Batch-encode all sentences in a single forward pass (cap at 1200 sentences for CPU speed)
    all_sent_vecs: list[list[float]] = []
    use_vecs = use_semantic_boundaries and 1 < total_sentences <= 1200
    if use_vecs:
        flat_sents = [s for _, sents in page_sentences for s in sents]
        all_sent_vecs = local_embed_texts(flat_sents)

    vec_offset = 0
    for page_num, sentences in page_sentences:
        sent_vecs = all_sent_vecs[vec_offset : vec_offset + len(sentences)] if use_vecs else []
        vec_offset += len(sentences)

        current: list[str] = []
        current_len = 0

        for i, sent in enumerate(sentences):
            if len(sent) > max_chars:
                if current:
                    chunks.append(TextChunk(chunk_index=chunk_idx, page_number=page_num, text=" ".join(current)))
                    chunk_idx += 1
                    current, current_len = [], 0
                for start in range(0, len(sent), target_chars - overlap_chars):
                    sub = sent[start : start + target_chars].strip()
                    if sub:
                        chunks.append(TextChunk(chunk_index=chunk_idx, page_number=page_num, text=sub))
                        chunk_idx += 1
                continue

            should_split = False
            if current and current_len + len(sent) + 1 > max_chars:
                should_split = True
            elif (
                use_vecs
                and current
                and current_len >= target_chars * 0.6
                and i > 0
                and cosine_similarity(sent_vecs[i - 1], sent_vecs[i]) < similarity_threshold
            ):
                should_split = True

            if should_split:
                chunk_text = " ".join(current)
                chunks.append(TextChunk(chunk_index=chunk_idx, page_number=page_num, text=chunk_text))
                chunk_idx += 1
                overlap: list[str] = []
                olen = 0
                for prev in reversed(current):
                    if olen + len(prev) > overlap_chars:
                        break
                    overlap.insert(0, prev)
                    olen += len(prev) + 1
                current = overlap
                current_len = sum(len(x) + 1 for x in current)

            current.append(sent)
            current_len += len(sent) + 1

        if current:
            chunks.append(TextChunk(chunk_index=chunk_idx, page_number=page_num, text=" ".join(current)))
            chunk_idx += 1

    return chunks
