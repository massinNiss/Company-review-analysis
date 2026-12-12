"""Render local Jupyter notebooks (.ipynb) into clean, script-free HTML for the web UI."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mistune
import nbformat
from bs4 import BeautifulSoup
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

ROOT_DIR = Path(__file__).resolve().parent.parent

_ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
_SLUG_ID_RE = re.compile(r"[^a-z0-9]+")

_MARKDOWN = mistune.create_markdown(
    escape=False,
    plugins=["table", "strikethrough"],
)
_PY_LEXER = PythonLexer()
_HTML_FMT = HtmlFormatter(cssclass="nb-code-highlight")
PYGMENTS_CSS = _HTML_FMT.get_style_defs(".nb-code-highlight")


@dataclass(frozen=True)
class NotebookMeta:
    slug: str
    title: str
    subtitle: str
    rel_path: str
    group: str


NOTEBOOK_CATALOG: list[NotebookMeta] = [
    NotebookMeta(
        slug="01_data_preparation",
        title="01 — Préparation des données",
        subtitle="Audit, nettoyage, fuite HARD & export autonome (487k avis)",
        rel_path="notebooks/01_data_preparation.ipynb",
        group="Pipeline principal",
    ),
    NotebookMeta(
        slug="02_model_training",
        title="02 — Entraînement & Évaluation",
        subtitle="CV 3 plis, comparaison de 3 modèles, benchmark manuel & export",
        rel_path="notebooks/02_model_training.ipynb",
        group="Pipeline principal",
    ),
]

_META_BY_SLUG = {item.slug: item for item in NOTEBOOK_CATALOG}
_RENDER_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def list_available_notebooks() -> list[NotebookMeta]:
    """Return notebook metadata entries whose backing .ipynb files exist on disk."""
    return [m for m in NOTEBOOK_CATALOG if (ROOT_DIR / m.rel_path).exists()]


def _sanitize_html_output(raw_html: str) -> str:
    """Strip embedded styles, scripts, and Colab widget buttons from HTML outputs."""
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup.find_all(["script", "style", "button"]):
        tag.decompose()
    return str(soup)


def _render_markdown_with_toc(
    source: str, toc: list[dict[str, Any]], counter: list[int]
) -> str:
    """Render markdown and inject anchor IDs into h1-h3 headings for navigation."""
    rendered = _MARKDOWN(source)
    soup = BeautifulSoup(rendered, "html.parser")
    for h in soup.find_all(["h1", "h2", "h3"]):
        text = h.get_text(" ", strip=True)
        if not text:
            continue
        counter[0] += 1
        base = _SLUG_ID_RE.sub("-", text.lower()).strip("-") or "section"
        anchor = f"sec-{counter[0]}-{base[:40]}"
        h["id"] = anchor
        toc.append({
            "id": anchor,
            "level": int(h.name[1]),
            "text": text,
        })
    return str(soup)


def _render_outputs(outputs: list[Any]) -> list[dict[str, str]]:
    """Convert nbformat cell outputs into structured safe HTML/text blocks."""
    rendered: list[dict[str, str]] = []
    stream_buf: list[str] = []

    def flush_stream() -> None:
        if stream_buf:
            txt = _ANSI_ESCAPE_RE.sub("", "".join(stream_buf)).strip("\r\n")
            if txt:
                rendered.append({"kind": "stream", "html": html.escape(txt)})
            stream_buf.clear()

    for out in outputs:
        otype = out.get("output_type")
        if otype == "stream":
            stream_buf.append(out.get("text", ""))
            continue

        flush_stream()

        if otype == "error":
            tb = "\n".join(out.get("traceback", []))
            tb = _ANSI_ESCAPE_RE.sub("", tb)
            rendered.append({"kind": "error", "html": html.escape(tb)})
            continue

        if otype in ("display_data", "execute_result"):
            data = out.get("data", {})
            if "image/png" in data:
                b64 = "".join(data["image/png"]).strip()
                rendered.append({
                    "kind": "image",
                    "html": f'<img class="nb-plot" src="data:image/png;base64,{b64}" alt="Visualisation du notebook" />',
                })
            elif "text/html" in data:
                raw_html = "".join(data["text/html"])
                clean_html = _sanitize_html_output(raw_html)
                rendered.append({"kind": "html", "html": clean_html})
            elif "text/plain" in data:
                plain = _ANSI_ESCAPE_RE.sub("", "".join(data["text/plain"]))
                rendered.append({"kind": "plain", "html": html.escape(plain)})

    flush_stream()
    return rendered


def render_notebook(slug: str) -> dict[str, Any]:
    """Load and render a registered notebook by slug, caching by file mtime."""
    meta = _META_BY_SLUG.get(slug)
    if meta is None:
        raise KeyError(f"Unknown notebook slug: {slug}")

    nb_path = ROOT_DIR / meta.rel_path
    if not nb_path.exists():
        raise FileNotFoundError(f"Notebook file not found: {nb_path}")

    mtime = nb_path.stat().st_mtime
    cached = _RENDER_CACHE.get(slug)
    if cached and cached[0] == mtime:
        return cached[1]

    nb = nbformat.read(nb_path, as_version=4)
    cells: list[dict[str, Any]] = []
    toc: list[dict[str, Any]] = []
    toc_counter = [0]
    code_idx = 0

    for cell in nb.cells:
        ctype = cell.get("cell_type")
        src = cell.get("source", "")
        if not str(src).strip() and not cell.get("outputs"):
            continue
        if ctype == "markdown":
            cells.append({
                "cell_type": "markdown",
                "html": _render_markdown_with_toc(src, toc, toc_counter),
            })
        elif ctype == "code":
            code_idx += 1
            exec_num = cell.get("execution_count") or code_idx
            cells.append({
                "cell_type": "code",
                "exec_count": exec_num,
                "code_html": highlight(src, _PY_LEXER, _HTML_FMT),
                "outputs": _render_outputs(cell.get("outputs", [])),
            })

    payload = {
        "meta": meta,
        "cells": cells,
        "toc": toc,
        "total_cells": len(cells),
        "code_cells": code_idx,
        "pygments_css": PYGMENTS_CSS,
    }
    _RENDER_CACHE[slug] = (mtime, payload)
    return payload
