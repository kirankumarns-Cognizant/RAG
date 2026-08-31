"""
backend/utils/file_parser.py
File parsing utilities supporting PDF, DOCX, TXT, CSV, HTML, and Markdown.
Returns a unified list of {"text": str, "metadata": dict} dicts.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Supported file extensions
SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".txt", ".csv",
    ".html", ".htm", ".md", ".markdown",
}


class FileParser:
    """
    Parse documents from various formats into a unified structure.

    Each returned document is a dict:
        {
            "text": str,           # extracted text content
            "metadata": {
                "source_file": str,
                "file_type": str,
                "page_number": int | None,  # PDF pages
                "row_index": int | None,    # CSV rows
                "section": str | None,      # headings / structural info
            }
        }
    """

    # ── Public API ────────────────────────────────────────────────────────────

    def parse(self, path: str) -> list[dict]:
        """
        Parse a single file and return a list of document dicts.

        Parameters
        ----------
        path : str
            Absolute or relative path to the file.

        Returns
        -------
        list[dict]
            List of {"text": str, "metadata": dict} entries.
        """
        from backend.utils.exceptions import (
            EmptyFileError,
            RAGFileNotFoundError,
            ParsingError,
            UnsupportedFileTypeError,
        )

        file_path = Path(path)

        if not file_path.exists():
            raise RAGFileNotFoundError(
                f"File does not exist: {path}",
                user_message=f"File not found: {file_path.name}",
            )

        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileTypeError(
                f"Unsupported file type: {ext}",
                user_message=(
                    f"File type '{ext}' is not supported. "
                    "Supported: PDF, DOCX, TXT, CSV, HTML, Markdown."
                ),
            )

        try:
            if ext == ".pdf":
                docs = self._parse_pdf(file_path)
            elif ext in (".docx", ".doc"):
                docs = self._parse_docx(file_path)
            elif ext == ".txt":
                docs = self._parse_txt(file_path)
            elif ext == ".csv":
                docs = self._parse_csv(file_path)
            elif ext in (".html", ".htm"):
                docs = self._parse_html(file_path)
            elif ext in (".md", ".markdown"):
                docs = self._parse_markdown(file_path)
            else:
                raise UnsupportedFileTypeError(f"Unexpected extension: {ext}")

        except (RAGFileNotFoundError, UnsupportedFileTypeError, EmptyFileError):
            raise
        except Exception as exc:
            raise ParsingError(
                f"Error parsing {file_path.name}: {exc}",
                cause=exc,
            ) from exc


        # Filter out empty documents
        docs = [d for d in docs if d.get("text", "").strip()]

        if not docs:
            raise EmptyFileError(
                f"No text content found in: {file_path.name}",
                user_message=f"The file '{file_path.name}' contained no readable text.",
            )

        return docs

    def parse_directory(self, folder_path: str) -> list[dict]:
        """
        Recursively parse all supported files in a directory.

        Unsupported files are skipped with a warning log.

        Parameters
        ----------
        folder_path : str
            Path to the directory.

        Returns
        -------
        list[dict]
            Combined list of document dicts from all parsed files.
        """
        from backend.utils.exceptions import RAGFileNotFoundError

        folder = Path(folder_path)
        if not folder.exists() or not folder.is_dir():
            raise RAGFileNotFoundError(
                f"Directory does not exist: {folder_path}",
                user_message=f"The folder '{folder_path}' was not found.",
            )

        all_docs: list[dict] = []

        for file_path in sorted(folder.rglob("*")):
            if not file_path.is_file():
                continue

            ext = file_path.suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                logger.warning("Skipping unsupported file: %s", file_path)
                continue

            try:
                docs = self.parse(str(file_path))
                all_docs.extend(docs)
                logger.info("Parsed %d sections from %s", len(docs), file_path.name)
            except Exception as exc:
                logger.warning("Failed to parse %s: %s", file_path, exc)

        return all_docs

    # ── Private parsers ───────────────────────────────────────────────────────

    def _parse_pdf(self, path: Path) -> list[dict]:
        """Extract text from a PDF file using PyMuPDF (fitz)."""
        import fitz  # PyMuPDF

        docs: list[dict] = []
        with fitz.open(str(path)) as pdf:
            for page_num, page in enumerate(pdf, start=1):
                text = page.get_text("text")
                if not text.strip():
                    continue
                docs.append({
                    "text": text,
                    "metadata": {
                        "source_file": str(path),
                        "file_type": "pdf",
                        "page_number": page_num,
                        "row_index": None,
                        "section": None,
                    },
                })
        return docs

    def _parse_docx(self, path: Path) -> list[dict]:
        """Extract paragraphs and tables from a DOCX file."""
        from docx import Document
        from docx.oxml.ns import qn

        doc = Document(str(path))
        docs: list[dict] = []
        current_section: str | None = None

        # --- Paragraphs ---
        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue

            # Detect heading to track section
            style_name = para.style.name if para.style else ""
            if style_name.startswith("Heading"):
                current_section = text

            docs.append({
                "text": text,
                "metadata": {
                    "source_file": str(path),
                    "file_type": "docx",
                    "page_number": None,
                    "row_index": None,
                    "section": current_section,
                },
            })

        # --- Tables ---
        for table_idx, table in enumerate(doc.tables):
            rows_text: list[str] = []
            for row in table.rows:
                row_cells = [cell.text.strip() for cell in row.cells]
                row_cells = [c for c in row_cells if c]
                if row_cells:
                    rows_text.append(" | ".join(row_cells))

            if rows_text:
                table_text = "\n".join(rows_text)
                docs.append({
                    "text": table_text,
                    "metadata": {
                        "source_file": str(path),
                        "file_type": "docx",
                        "page_number": None,
                        "row_index": None,
                        "section": f"Table {table_idx + 1}",
                    },
                })

        return docs

    def _parse_txt(self, path: Path) -> list[dict]:
        """Read a plain-text file, splitting on blank lines into sections."""
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = path.read_text(encoding="latin-1")

        # Split on double newlines to get paragraphs / sections
        paragraphs = re.split(r"\n{2,}", content)
        docs: list[dict] = []

        for idx, para in enumerate(paragraphs):
            text = para.strip()
            if not text:
                continue
            docs.append({
                "text": text,
                "metadata": {
                    "source_file": str(path),
                    "file_type": "txt",
                    "page_number": None,
                    "row_index": None,
                    "section": f"Section {idx + 1}",
                },
            })

        return docs

    def _parse_csv(self, path: Path) -> list[dict]:
        """Convert each CSV row to a descriptive text string."""
        import pandas as pd

        try:
            df = pd.read_csv(str(path))
        except Exception:
            # Try with different separator
            df = pd.read_csv(str(path), sep=None, engine="python")

        docs: list[dict] = []
        columns = list(df.columns)

        for row_idx, row in df.iterrows():
            # Build a descriptive sentence: "col1: val1; col2: val2; ..."
            parts = []
            for col in columns:
                val = row[col]
                if pd.notna(val):
                    parts.append(f"{col}: {val}")
            text = "; ".join(parts)
            if not text.strip():
                continue

            docs.append({
                "text": text,
                "metadata": {
                    "source_file": str(path),
                    "file_type": "csv",
                    "page_number": None,
                    "row_index": int(row_idx),  # type: ignore[arg-type]
                    "section": None,
                },
            })

        return docs

    def _parse_html(self, path: Path) -> list[dict]:
        """Extract clean text from an HTML file using BeautifulSoup."""
        from bs4 import BeautifulSoup

        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = path.read_text(encoding="latin-1")

        soup = BeautifulSoup(content, "html.parser")

        # Remove script and style elements
        for tag in soup(["script", "style", "noscript", "head"]):
            tag.decompose()

        # Try to detect sections from headings
        docs: list[dict] = []
        current_section: str | None = None

        for element in soup.find_all(True):
            tag_name = element.name

            if tag_name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                current_section = element.get_text(strip=True)
            elif tag_name in ("p", "li", "td", "th", "div", "article", "section"):
                text = element.get_text(separator=" ", strip=True)
                # Only include leaf-level content to avoid duplication
                if text and not element.find(
                    ["p", "li", "div", "article", "section"]
                ):
                    docs.append({
                        "text": text,
                        "metadata": {
                            "source_file": str(path),
                            "file_type": "html",
                            "page_number": None,
                            "row_index": None,
                            "section": current_section,
                        },
                    })

        # Fallback: if no leaf content found, use full stripped text
        if not docs:
            full_text = soup.get_text(separator="\n", strip=True)
            if full_text.strip():
                docs.append({
                    "text": full_text,
                    "metadata": {
                        "source_file": str(path),
                        "file_type": "html",
                        "page_number": None,
                        "row_index": None,
                        "section": None,
                    },
                })

        return docs

    def _parse_markdown(self, path: Path) -> list[dict]:
        """Convert Markdown to HTML, then extract clean text."""
        import markdown as md_lib
        from bs4 import BeautifulSoup

        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = path.read_text(encoding="latin-1")

        # Convert Markdown → HTML
        html_content = md_lib.markdown(
            content,
            extensions=["tables", "fenced_code", "toc"],
        )

        soup = BeautifulSoup(html_content, "html.parser")
        docs: list[dict] = []
        current_section: str | None = None

        for element in soup.find_all(True):
            tag_name = element.name

            if tag_name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                current_section = element.get_text(strip=True)
            elif tag_name in ("p", "li", "td", "th", "pre", "code"):
                text = element.get_text(separator=" ", strip=True)
                if text and not element.find(["p", "li"]):
                    docs.append({
                        "text": text,
                        "metadata": {
                            "source_file": str(path),
                            "file_type": "markdown",
                            "page_number": None,
                            "row_index": None,
                            "section": current_section,
                        },
                    })

        # Fallback
        if not docs:
            full_text = soup.get_text(separator="\n", strip=True)
            if full_text.strip():
                docs.append({
                    "text": full_text,
                    "metadata": {
                        "source_file": str(path),
                        "file_type": "markdown",
                        "page_number": None,
                        "row_index": None,
                        "section": None,
                    },
                })

        return docs
