"""
backend/core/chunker.py
Smart text chunking with automatic strategy selection.
Supports semantic (sentence-based) and fixed-size (token-based) chunking.
"""

from __future__ import annotations

import logging
import re
from typing import Literal

import nltk

# Download required NLTK data at module import time
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

logger = logging.getLogger(__name__)

StrategyType = Literal["semantic", "fixed", "auto"]


class SmartChunker:
    """
    Chunk documents using either semantic (sentence-aware) or fixed-size
    (token-based) strategies with automatic strategy selection.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ── Public API ────────────────────────────────────────────────────────────

    def chunk(
        self,
        documents: list[dict],
        strategy: StrategyType = "auto",
    ) -> list[dict]:
        """
        Chunk a list of document dicts.

        Parameters
        ----------
        documents : list[dict]
            Each dict: {"text": str, "metadata": dict}
        strategy : str
            "auto" | "semantic" | "fixed"

        Returns
        -------
        list[dict]
            Each chunk: {
                "text": str,
                "chunk_index": int,
                "strategy_used": str,
                "metadata": dict   (inherits from source doc + adds chunk info)
            }
        """
        from backend.utils.exceptions import ChunkingError

        all_chunks: list[dict] = []
        global_chunk_index = 0

        for doc in documents:
            text = doc.get("text", "")
            metadata = doc.get("metadata", {})
            file_type = metadata.get("file_type", "")

            if not text.strip():
                continue

            # Determine strategy for this document
            if strategy == "auto":
                chosen_strategy = self.detect_strategy(text, file_type)
            else:
                chosen_strategy = strategy

            try:
                if chosen_strategy == "semantic":
                    raw_chunks = self._semantic_chunk(text)
                else:
                    raw_chunks = self._fixed_chunk(text)
            except Exception as exc:
                raise ChunkingError(
                    f"Failed to chunk document from {metadata.get('source_file', 'unknown')}: {exc}",
                    cause=exc,
                ) from exc

            for chunk_text in raw_chunks:
                chunk_text = chunk_text.strip()
                if not chunk_text:
                    continue

                chunk_metadata = dict(metadata)
                chunk_metadata["chunk_index"] = global_chunk_index
                chunk_metadata["strategy_used"] = chosen_strategy

                all_chunks.append({
                    "text": chunk_text,
                    "chunk_index": global_chunk_index,
                    "strategy_used": chosen_strategy,
                    "metadata": chunk_metadata,
                })
                global_chunk_index += 1

        return all_chunks

    def detect_strategy(self, text: str, file_type: str) -> StrategyType:
        """
        Automatically pick a chunking strategy based on content characteristics.

        Rules:
        - CSV → always "fixed"
        - Short texts (< 200 chars) → "fixed"
        - Heavily tabular / numeric text → "fixed"
        - Prose / narrative text → "semantic"
        - Default for PDF/DOCX/TXT/MD → "semantic"
        """
        # CSV always uses fixed chunking
        if file_type == "csv":
            return "fixed"

        # Very short text → fixed
        if len(text.strip()) < 200:
            return "fixed"

        # Detect table-like patterns: pipe characters, tab-separated columns,
        # or lines that are mostly numbers/short tokens
        lines = text.strip().splitlines()
        if lines:
            pipe_lines = sum(1 for ln in lines if "|" in ln)
            tab_lines = sum(1 for ln in lines if "\t" in ln)
            numeric_lines = sum(
                1 for ln in lines
                if len(ln.strip()) > 0 and len(re.findall(r"\b\d+[\.,]?\d*\b", ln)) >= 3
            )

            table_ratio = (pipe_lines + tab_lines + numeric_lines) / len(lines)
            if table_ratio > 0.4:
                return "fixed"

        # Default to semantic for prose-rich formats
        if file_type in ("pdf", "docx", "doc", "txt", "markdown", "html"):
            return "semantic"

        # Check for sentence-rich prose
        sentence_count = len(re.findall(r"[.!?]+\s", text))
        word_count = len(text.split())
        if word_count > 0 and sentence_count / max(word_count / 10, 1) > 0.5:
            return "semantic"

        return "fixed"

    # ── Fixed-size chunking ───────────────────────────────────────────────────

    def _fixed_chunk(self, text: str) -> list[str]:
        """
        Split text by token count (word count as proxy).
        Tries not to split mid-sentence.
        Applies overlap by copying tail tokens to the next chunk.
        """
        words = text.split()
        if not words:
            return []

        chunks: list[str] = []
        start = 0

        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            # Try to end at a sentence boundary if we're not at the very end
            if end < len(words):
                # Find the last sentence-ending punctuation within the chunk
                last_boundary = _last_sentence_boundary(chunk_text)
                if last_boundary > len(chunk_text) // 2:
                    # Only trim if we keep at least half the chunk
                    chunk_text = chunk_text[:last_boundary].strip()

            chunks.append(chunk_text)

            # Advance by chunk_size minus overlap
            advance = max(self.chunk_size - self.chunk_overlap, 1)
            start += advance

        return [c for c in chunks if c.strip()]

    # ── Semantic chunking ─────────────────────────────────────────────────────

    def _semantic_chunk(self, text: str) -> list[str]:
        """
        Split text using NLTK sentence tokenizer, respecting paragraph
        boundaries.  Overlap is achieved by carrying the last N sentences
        into the next chunk.
        """
        # Split into paragraphs first
        paragraphs = re.split(r"\n{2,}", text)

        all_sentences: list[str] = []
        paragraph_breaks: set[int] = set()  # sentence indices that follow a paragraph break

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            try:
                sentences = nltk.sent_tokenize(para)
            except Exception:
                sentences = [para]

            paragraph_breaks.add(len(all_sentences))
            all_sentences.extend(sentences)

        if not all_sentences:
            return [text]

        chunks: list[str] = []
        current_sentences: list[str] = []
        current_token_count = 0
        overlap_sentences: list[str] = []

        # Calculate how many sentences to carry over for overlap
        overlap_tokens_target = self.chunk_overlap

        def sentences_token_count(sents: list[str]) -> int:
            return sum(len(s.split()) for s in sents)

        for sent_idx, sentence in enumerate(all_sentences):
            sent_tokens = len(sentence.split())

            # Check if we should flush at a paragraph boundary
            at_paragraph_break = sent_idx in paragraph_breaks and current_sentences

            if at_paragraph_break or (current_token_count + sent_tokens > self.chunk_size and current_sentences):
                # Emit the current chunk
                chunks.append(" ".join(current_sentences))

                # Compute overlap: take sentences from the end of the current
                # chunk until we reach overlap_tokens_target
                overlap_sentences = _tail_sentences(current_sentences, overlap_tokens_target)
                current_sentences = list(overlap_sentences)
                current_token_count = sentences_token_count(current_sentences)

            current_sentences.append(sentence)
            current_token_count += sent_tokens

        # Flush the last chunk
        if current_sentences:
            chunks.append(" ".join(current_sentences))

        return [c for c in chunks if c.strip()]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _last_sentence_boundary(text: str) -> int:
    """
    Return the character index just after the last sentence-ending
    punctuation (.  !  ?) in ``text``.  Returns 0 if none found.
    """
    matches = list(re.finditer(r"[.!?][\s\"\')]*\s", text))
    if not matches:
        return 0
    last_match = matches[-1]
    return last_match.end()


def _tail_sentences(sentences: list[str], token_target: int) -> list[str]:
    """
    Return the shortest tail of ``sentences`` whose total token count
    is >= ``token_target``.  Returns the last sentence at minimum.
    """
    result: list[str] = []
    count = 0
    for sent in reversed(sentences):
        result.insert(0, sent)
        count += len(sent.split())
        if count >= token_target:
            break
    return result
