"""Convert a '# %%'-cell python script into a Jupyter notebook:  python build_notebook.py src.py out.ipynb"""
import re
import sys

import nbformat


def convert(src, dst):
    text = open(src).read()
    chunks = re.split(r"^# %%(.*)$", text, flags=re.M)
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if chunks[0].strip():
        nb.cells.append(nbformat.v4.new_code_cell(chunks[0].strip()))
    for header, body in zip(chunks[1::2], chunks[2::2]):
        body = body.strip("\n")
        if "[markdown]" in header:
            md = "\n".join(re.sub(r"^# ?", "", line) for line in body.splitlines())
            nb.cells.append(nbformat.v4.new_markdown_cell(md.strip()))
        elif body.strip():
            nb.cells.append(nbformat.v4.new_code_cell(body))
    nbformat.write(nb, dst)


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
