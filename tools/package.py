"""Zip model folders into release assets and write SHA256SUMS.txt.  python package.py"""
import hashlib, pathlib, zipfile
ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "release" / "build" / "assets"; OUT.mkdir(parents=True, exist_ok=True)
JOBS = {  # asset name -> source folder
    "base-blend-070-openvino": ROOT / "release/build/blend-orig-stage3-070-openvino",
    "large-blend-070-openvino": ROOT / "release/build/large-blend-070-openvino",
    "base-blend-070-pytorch": ROOT / "models/blend-orig-stage3-070",
    "large-blend-070-pytorch": ROOT / "models/large-blend-070",
}
sums = []
for name, src in JOBS.items():
    z = OUT / f"{name}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as f:
        for p in sorted(src.iterdir()):
            if p.is_file():
                f.write(p, f"{name}/{p.name}")
    h = hashlib.sha256()
    with open(z, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    sums.append(f"{h.hexdigest()}  {z.name}")
    print(z.name, f"{z.stat().st_size/2**20:.0f} MiB")
(OUT / "SHA256SUMS.txt").write_bytes(("\n".join(sums) + "\n").encode())
