"""Render the Mermaid sources in docs/diagrams/*.mmd to SVG files next to them.

PyPI does not render Mermaid, so the README shows these SVGs. Edit the ``.mmd`` file, then run:

    python scripts/render_diagrams.py

Rendering uses the official Mermaid library (pinned version, checksum-verified) inside a
headless Chrome or Chromium, so no Node.js toolchain is needed. Nothing is sent to a remote
rendering service. Set ``CHROME=/path/to/chrome`` if the browser is not found automatically.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

MERMAID_VERSION = "11.4.1"
MERMAID_URL = f"https://cdn.jsdelivr.net/npm/mermaid@{MERMAID_VERSION}/dist/mermaid.min.js"
MERMAID_SHA256 = "a43bc1afd446f9c4cc66ac5dd45d02e8d65e26fc5344ec0ef787f88d6ddb6f9e"

REPO_ROOT = Path(__file__).resolve().parents[1]
DIAGRAM_DIR = REPO_ROOT / "docs" / "diagrams"
CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "veyra"

# Helvetica (macOS) and Arial (Windows, Linux) have near-identical metrics, so the label boxes
# Mermaid measures here still fit the text wherever the SVG is viewed
FONT_STACK = "Helvetica, Arial, sans-serif"

# Neutral, print-friendly palette (slate greys, one blue accent), readable on light pages
MERMAID_CONFIG = {
    "startOnLoad": False,
    "securityLevel": "strict",
    "theme": "base",
    "fontFamily": FONT_STACK,
    "flowchart": {
        "htmlLabels": False,
        "curve": "basis",
        "padding": 16,
        "nodeSpacing": 40,
        "rankSpacing": 56,
    },
    "sequence": {"mirrorActors": False, "showSequenceNumbers": False},
    "themeVariables": {
        "fontFamily": FONT_STACK,
        "fontSize": "14px",
        "background": "#ffffff",
        "primaryColor": "#ffffff",
        "primaryTextColor": "#0f172a",
        "primaryBorderColor": "#475569",
        "secondaryColor": "#eff6ff",
        "tertiaryColor": "#f8fafc",
        "lineColor": "#64748b",
        "textColor": "#0f172a",
        "clusterBkg": "#f8fafc",
        "clusterBorder": "#cbd5e1",
        "edgeLabelBackground": "#ffffff",
        "actorBkg": "#ffffff",
        "actorBorder": "#475569",
        "actorTextColor": "#0f172a",
        "actorLineColor": "#cbd5e1",
        "signalColor": "#334155",
        "signalTextColor": "#0f172a",
        "labelBoxBkgColor": "#eff6ff",
        "labelBoxBorderColor": "#2563eb",
        "labelTextColor": "#1e3a8a",
        "loopTextColor": "#1e3a8a",
        "noteBkgColor": "#fefce8",
        "noteBorderColor": "#ca8a04",
        "noteTextColor": "#422006",
        "activationBkgColor": "#eff6ff",
        "sequenceNumberColor": "#ffffff",
    },
}

_PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><script src="mermaid.min.js"></script></head>
<body>{slots}<script>
(async () => {{
  mermaid.initialize({config});
  const sources = {sources};
  const ids = {ids};
  for (let i = 0; i < sources.length; i++) {{
    try {{
      const {{ svg }} = await mermaid.render(ids[i], sources[i]);
      const holder = document.createElement("div");
      holder.innerHTML = svg;
      // XMLSerializer yields well-formed XML, unlike the HTML serialization of --dump-dom
      document.getElementById("out" + i).textContent =
        new XMLSerializer().serializeToString(holder.querySelector("svg"));
    }} catch (err) {{
      document.getElementById("out" + i).setAttribute("data-error", String(err));
    }}
  }}
  document.body.setAttribute("data-done", "1");
}})();
</script></body></html>
"""


def find_chrome() -> str:
    candidates = [
        os.environ.get("CHROME", ""),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        *(shutil.which(n) or "" for n in ("google-chrome", "chromium", "chromium-browser")),
    ]
    for path in candidates:
        if path and Path(path).exists():
            return path
    raise SystemExit("Chrome/Chromium not found; set CHROME=/path/to/browser")


def mermaid_js() -> Path:
    path = CACHE_DIR / f"mermaid-{MERMAID_VERSION}.min.js"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(MERMAID_URL, timeout=60) as resp:  # noqa: S310 - pinned URL
            data = resp.read()
        path.write_bytes(data)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != MERMAID_SHA256:
        path.unlink()
        raise SystemExit(f"mermaid.min.js checksum mismatch ({digest}); refusing to use it")
    return path


def _finalize_svg(svg: str, name: str) -> str:
    """Turn Mermaid's output into a standalone, valid SVG file with a white background."""
    svg = re.sub(
        r'style="max-width:\s*([\d.]+)px;[^"]*"',
        r'style="max-width: \1px; background-color: #ffffff;"',
        svg,
        count=1,
    )
    if 'xmlns="http://www.w3.org/2000/svg"' not in svg[:500]:
        svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    ET.fromstring(svg)  # must be well-formed XML to display via <img>
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + svg + "\n"


def render(names: list[str]) -> None:
    sources = [(DIAGRAM_DIR / f"{n}.mmd").read_text(encoding="utf-8") for n in names]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copy(mermaid_js(), work / "mermaid.min.js")
        slots = "".join(f'<textarea id="out{i}"></textarea>' for i in range(len(names)))
        page = _PAGE.format(
            slots=slots,
            config=json.dumps(MERMAID_CONFIG),
            sources=json.dumps(sources),
            ids=json.dumps([f"veyra-{n}" for n in names]),
        )
        (work / "render.html").write_text(page, encoding="utf-8")
        dom = subprocess.run(
            [
                find_chrome(),
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--allow-file-access-from-files",
                f"--user-data-dir={work / 'profile'}",
                "--virtual-time-budget=30000",
                "--dump-dom",
                (work / "render.html").as_uri(),
            ],
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        ).stdout
    if 'data-done="1"' not in dom:
        raise SystemExit("Mermaid did not finish rendering in headless Chrome")
    for i, name in enumerate(names):
        match = re.search(
            rf'<textarea id="out{i}"( data-error="([^"]*)")?>(.*?)</textarea>', dom, re.S
        )
        if not match or match.group(1):
            error = html.unescape(match.group(2)) if match else "missing output"
            raise SystemExit(f"{name}.mmd failed to render: {error}")
        out = DIAGRAM_DIR / f"{name}.svg"
        svg = html.unescape(match.group(3))
        out.write_text(_finalize_svg(svg, name), encoding="utf-8")
        print(f"wrote {out.relative_to(REPO_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="Diagram names (default: every .mmd file)")
    args = parser.parse_args()
    names = args.names or sorted(p.stem for p in DIAGRAM_DIR.glob("*.mmd"))
    render(names)


if __name__ == "__main__":
    main()
