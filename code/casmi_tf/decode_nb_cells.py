"""Track P3: unpack the b85+lzma 'stored losslessly' cells of a public notebook into plain .py files (no execution)."""
import ast, base64, json, lzma, sys
from pathlib import Path

nb, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
for i, c in enumerate(cells):
    s = "".join(c["source"])
    (out / f"cell_{i:02d}_raw.{ 'py' if c['cell_type'] == 'code' else 'md'}").write_text(s, encoding="utf-8")
    if c["cell_type"] != "code" or "b85decode" not in s:
        continue
    blobs = [n.value for n in ast.walk(ast.parse(s)) if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 200]
    for k, b in enumerate(blobs):
        try:
            raw = lzma.decompress(base64.b85decode(b))
        except Exception as e:
            print(i, k, "not b85/lzma:", type(e).__name__); continue
        try:
            (out / f"cell_{i:02d}_dec{k}.py").write_text(raw.decode("utf-8"), encoding="utf-8")
            print(i, k, len(raw), "text")
        except UnicodeDecodeError:
            (out / f"cell_{i:02d}_dec{k}.bin").write_bytes(raw); print(i, k, len(raw), "binary")
