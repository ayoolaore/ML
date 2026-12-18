import sys, nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell
src, out = sys.argv[1], sys.argv[2]
cells, kind, buf = [], None, []
def flush():
    if kind is None: return
    text = "\n".join(buf).strip("\n")
    if kind == "md":
        text = "\n".join(l[2:] if l.startswith("# ") else l[1:] if l.startswith("#") else l for l in text.split("\n"))
        cells.append(new_markdown_cell(text))
    elif text:
        cells.append(new_code_cell(text))
for line in open(src).read().split("\n"):
    if line.startswith("# %%"):
        flush(); kind = "md" if "[markdown]" in line else "code"; buf = []
    else:
        buf.append(line)
flush()
nb = new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
nbformat.validate(nb); nbformat.write(nb, out); print("wrote", out, len(cells), "cells")
