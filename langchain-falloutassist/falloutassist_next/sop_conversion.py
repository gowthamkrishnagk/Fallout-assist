"""Deterministic source-to-Markdown conversion; never generate corrective actions."""
from __future__ import annotations

import io
import re
import zipfile
from xml.etree import ElementTree as ET

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
W = "{" + NS["w"] + "}"
HEADINGS = r"When to use|Preconditions|Prerequisites|Workaround|Procedure|Steps|Resolution|Fix|Verify the result|When to stop"


def _xml(archive, name):
    if name not in archive.namelist():
        return None
    if archive.getinfo(name).file_size > 40 * 1024 * 1024:
        raise ValueError("The Word document contains too much expanded XML.")
    raw = archive.read(name)
    if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
        raise ValueError("This Word XML format is not supported.")
    try:
        return ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError("The Word document contains invalid XML.") from exc


def _text(node):
    if node.tag in {W + "del", W + "moveFrom"}:
        return ""
    if node.tag == W + "t":
        return node.text or ""
    if node.tag == W + "tab":
        return "\t"
    if node.tag in {W + "br", W + "cr"}:
        return "\n"
    return "".join(_text(child) for child in node)


def _val(node, path, default=""):
    found = node.find(path, NS) if node is not None else None
    return found.get(W + "val", default) if found is not None else default


def _word_markdown(content: bytes) -> tuple[str, list[str]]:
    notes = []
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        document = _xml(archive, "word/document.xml")
        styles_xml = _xml(archive, "word/styles.xml")
        numbering = _xml(archive, "word/numbering.xml")
    styles = {} if styles_xml is None else {
        node.get(W + "styleId"): node for node in styles_xml.findall("w:style", NS)}
    abstracts = {} if numbering is None else {
        node.get(W + "abstractNumId"): node for node in numbering.findall("w:abstractNum", NS)}
    nums = {} if numbering is None else {
        node.get(W + "numId"): node for node in numbering.findall("w:num", NS)}
    counters = {}

    def paragraph(node):
        text = _text(node).strip()
        if not text:
            return ""
        style_id = _val(node, "w:pPr/w:pStyle")
        style = styles.get(style_id)
        outline = _val(node, "w:pPr/w:outlineLvl") or _val(style, "w:pPr/w:outlineLvl")
        style_name = _val(style, "w:name") or style_id
        match = re.fullmatch(r"Heading\s*([1-6])", style_name, re.I)
        if outline.isdigit() and int(outline) < 6:
            return "#" * (int(outline) + 1) + " " + text
        if match:
            return "#" * int(match[1]) + " " + text
        numbering_props = node.find("w:pPr/w:numPr", NS)
        if numbering_props is None and style is not None:
            numbering_props = style.find("w:pPr/w:numPr", NS)
        num_id = _val(numbering_props, "w:numId")
        if num_id and num_id != "0":
            level = _val(numbering_props, "w:ilvl", "0")
            level_number = min(int(level), 8) if level.isdigit() else 0
            definition = nums.get(num_id)
            abstract = abstracts.get(_val(definition, "w:abstractNumId"))
            spec = abstract.find(f"w:lvl[@w:ilvl='{level_number}']", NS) if abstract is not None else None
            fmt = _val(spec, "w:numFmt")
            start = _val(spec, "w:start", "1")
            override = definition.find(f"w:lvlOverride[@w:ilvl='{level_number}']", NS) if definition is not None else None
            start = _val(override, "w:startOverride", start)
            if fmt == "bullet":
                marker = "-"
            elif fmt == "decimal":
                key = (num_id, level_number)
                counters[key] = counters.get(key, int(start) - 1 if start.isdigit() else 0) + 1
                for child in list(counters):
                    if child[0] == num_id and child[1] > level_number:
                        del counters[child]
                marker = f"{counters[key]}."
            else:
                notes.append("Complex or unavailable Word numbering needs comparison with the original.")
                marker = "-"
            return "    " * level_number + marker + " " + text
        if re.fullmatch(HEADINGS + r":?", text, re.I):
            return "# " + text.rstrip(":")
        return text

    parts = []
    body = document.find("w:body", NS)
    for node in body:
        if node.tag == W + "p":
            parts.append(paragraph(node))
        elif node.tag == W + "tbl":
            rows = []
            for row in node.findall("w:tr", NS):
                cells = ["<br>".join(_text(p).strip() for p in cell.findall(".//w:p", NS))
                         .replace("|", "\\|").replace("\n", "<br>") for cell in row.findall("w:tc", NS)]
                rows.append(cells)
            if rows:
                width = max(map(len, rows))
                for index, row in enumerate(rows):
                    parts.append("|" + "|".join(row + [""] * (width - len(row))) + "|")
                    if index == 0:
                        parts.append("|" + "|".join(["---"] * width) + "|")
                parts.append("")
    if document.find(".//w:drawing", NS) is not None or document.find(".//w:pict", NS) is not None:
        notes.append("Word images are not transcribed; inspect the original for image-based instructions.")
    return "\n".join(parts).strip(), list(dict.fromkeys(notes))


def to_markdown(filename: str, content: bytes, extracted: str) -> tuple[str, dict]:
    suffix = filename.rsplit(".", 1)[-1].lower()
    notes = []
    if suffix == "docx":
        text, notes = _word_markdown(content)
        method = "word-xml-to-markdown"
    else:
        text = extracted
        method = "markdown-preserved" if suffix == "md" else "text-to-markdown"
        if suffix != "md":
            text = re.sub(r"(?im)^(" + HEADINGS + r"):?[ \t]*$", r"# \1", text)
        if suffix == "pdf":
            notes.append("PDF text extraction may lose layout, tables or image instructions; compare with the original.")
    return text, {"method": method, "source_format": suffix, "notes": notes}
