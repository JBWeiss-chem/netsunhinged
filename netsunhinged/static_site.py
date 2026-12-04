"""Static build: the web app as plain files (e.g. for GitHub Pages), without a server.

The page runs the Python package in the browser with Pyodide (``static/worker.js``). The folder
holds the front end and ``netsunhinged-<hash>.zip`` (the package with its examples; the content
hash in the name keeps browsers from using an outdated copy). Pyodide, numpy and scipy are
loaded from ``pyodide_url``.
"""

from __future__ import annotations

import glob
import hashlib
import io
import os
import re
import shutil
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/"


def package_zip():
    """The package's modules and examples as zip bytes (reproducible: fixed timestamps).

    examples_local/ lies outside the package and stays private."""
    files = [(f"netsunhinged/{n}", os.path.join(HERE, n))
             for n in sorted(os.listdir(HERE)) if n.endswith(".py")]
    ex = os.path.join(HERE, "examples")
    files += [(f"netsunhinged/examples/{n}", os.path.join(ex, n))
              for n in sorted(os.listdir(ex)) if n.lower().endswith((".cif", ".json"))]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for arc, path in files:
            with open(path, "rb") as fh:
                z.writestr(zipfile.ZipInfo(arc, date_time=(1980, 1, 1, 0, 0, 0)), fh.read(),
                           compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def build(out, pyodide_url=PYODIDE_URL):
    """Write the static site to the folder ``out`` (replaced if it exists). -> list of files."""
    if not pyodide_url.endswith("/"):
        pyodide_url += "/"
    if os.path.exists(out):
        if not glob.glob(os.path.join(out, "netsunhinged-*.zip")):
            raise ValueError(f"{out} exists and is not a previous static build; choose another folder")
        shutil.rmtree(out)
    shutil.copytree(os.path.join(HERE, "static"), out, ignore=shutil.ignore_patterns(".*", "__pycache__"))
    data = package_zip()
    zname = f"netsunhinged-{hashlib.sha256(data).hexdigest()[:12]}.zip"
    with open(os.path.join(out, zname), "wb") as fh:
        fh.write(data)
    page = os.path.join(out, "index.html")
    with open(page, encoding="utf-8") as fh:
        html = fh.read()
    html, n = re.subn(r"<html([^>]*)>", lambda m: f'<html{m.group(1)} data-mode="static" '
                      f'data-pyodide="{pyodide_url}" data-package="{zname}">', html, count=1)
    if n != 1:
        raise RuntimeError("no <html> tag in static/index.html")
    with open(page, "w", encoding="utf-8") as fh:
        fh.write(html)
    # GitHub Pages: serve the files as they are (no Jekyll processing)
    open(os.path.join(out, ".nojekyll"), "w").close()
    return sorted(os.path.relpath(os.path.join(d, f), out) for d, _, fs in os.walk(out) for f in fs)
