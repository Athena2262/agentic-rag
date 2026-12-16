"""Clean raw handbook markdown: parse front matter, strip Hugo shortcodes and HTML noise."""

from __future__ import annotations

import re
from dataclasses import dataclass

import yaml

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
# {{< shortcode args >}} and {{% shortcode %}}: drop the tag, keep any inner content.
_SHORTCODE = re.compile(r"\{\{[<%].*?[%>]\}\}", re.DOTALL)
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_BLANK_LINES = re.compile(r"\n{3,}")


@dataclass
class CleanDoc:
    title: str
    description: str
    body: str


def clean_markdown(raw: str, fallback_title: str = "") -> CleanDoc:
    meta: dict = {}
    m = _FRONT_MATTER.match(raw)
    if m:
        try:
            meta = yaml.safe_load(m.group(1)) or {}
        except yaml.YAMLError:
            meta = {}
        raw = raw[m.end():]

    text = _HTML_COMMENT.sub("", raw)
    text = _SHORTCODE.sub("", text)
    text = _HTML_TAG.sub("", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    text = _BLANK_LINES.sub("\n\n", text).strip()

    title = str(meta.get("title") or fallback_title).strip()
    description = str(meta.get("description") or "").strip()
    return CleanDoc(title=title, description=description, body=text)
