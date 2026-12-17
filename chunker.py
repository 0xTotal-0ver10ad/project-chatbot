"""Turns notebooks into text chunks (pure Python, no ML dependencies)."""
import json, re

MAX_CHARS = 1000  # keeps each chunk within what MiniLM embeds well


def _split_code(code):
    parts, cur = [], ""
    for line in code.splitlines(keepends=True):
        if len(cur) + len(line) > MAX_CHARS and cur:
            parts.append(cur)
            cur = ""
        cur += line
    if cur:
        parts.append(cur)
    return parts or [""]


def chunk_notebook(path, name):
    nb = json.load(open(path, encoding="utf-8"))
    cells = nb["cells"]

    # last cell that defines each function: earlier definitions are drafts
    last_def = {}
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            for fn in re.findall(r"^def\s+(\w+)\s*\(", "".join(c["source"]), re.M):
                last_def[fn] = i

    chunks, md = [], ""
    for i, c in enumerate(cells):
        src = "".join(c["source"]).strip()
        if not src:
            continue
        if c["cell_type"] == "markdown":
            md = src
            continue

        out = ""
        for o in c.get("outputs", []):
            out += "".join(o.get("text", [])) or "".join(o.get("data", {}).get("text/plain", []))

        note = ""
        for fn in re.findall(r"^def\s+(\w+)\s*\(", src, re.M):
            if last_def[fn] != i:
                note += f"NOTE: earlier draft of {fn}(), superseded by the version in cell {last_def[fn]}.\n"
            else:
                note += f"NOTE: final version of {fn}().\n"

        header = f"[{name} | cell {i}]\n{md}\n{note}".strip() + "\n\n"
        parts = _split_code(src)
        for p, code in enumerate(parts):
            text = header + f"```python\n{code.strip()}\n```"
            if p == len(parts) - 1 and out.strip():
                text += f"\n\nOutput:\n{out.strip()[:700]}"
            chunks.append({"text": text, "file": name, "cell": i, "part": p})
        md = ""
    return chunks
