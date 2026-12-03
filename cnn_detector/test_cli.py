"""Smoke test independente de bibliotecas Python: dataset PNG/VOC com multiplos objetos."""
import csv
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

EXE = str(Path(__file__).resolve().parent / "detector_cpu")


def run(*args, ok=True):
    p = subprocess.run([EXE, *map(str, args)], text=True, capture_output=True)
    assert (p.returncode == 0) == ok, p.stdout + p.stderr
    return p


def png():
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    pixels = b"".join(b"\0" + bytes(230 if 5 <= x < 13 and 5 <= y < 14 else 160 if 18 <= x < 27 and 16 <= y < 28 else 30 for x in range(32)) for y in range(32))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")


with tempfile.TemporaryDirectory(prefix="pcb-cnn-cli-") as tmp:
    base = Path(tmp)
    root, splits, out = base / "dataset", base / "splits", base / "run"
    (root / "images" / "Missing_hole").mkdir(parents=True)
    (root / "Annotations" / "Missing_hole").mkdir(parents=True)
    for group in range(1, 5):
        name = f"{group:02d}_sample"
        (root / "images" / "Missing_hole" / f"{name}.png").write_bytes(png())
        # Duas classes na mesma imagem; a segunda difere da pasta.
        xml = f"<annotation><filename>{name}.png</filename>"
        for cls, coords in [("missing_hole", (6, 6, 13, 14)), ("short", (19, 17, 27, 28))]:
            xml += f"<object><name>{cls}</name><bndbox>" + "".join(f"<{k}>{v}</{k}>" for k, v in zip(("xmin", "ymin", "xmax", "ymax"), coords)) + "</bndbox></object>"
        (root / "Annotations" / "Missing_hole" / f"{name}.xml").write_text(xml + "</annotation>")
    run("prepare", root, splits)
    groups = [{line.split("\t")[2] for line in (splits / name).read_text().splitlines()} for name in ("train.tsv", "val.tsv", "test.tsv")]
    assert all(groups) and not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    run("train", root, splits, out, 1, 32, 2, 8, .003)
    assert (out / "best.bin").exists() and len(list(csv.DictReader((out / "history.csv").open()))) == 1
    run("detect", out / "best.bin", root / "images/Missing_hole/01_sample.png", base / "detections.csv", .01)
    assert (base / "detections.csv").read_text().startswith("classe,confianca")
    run("evaluate", out / "best.bin", root, splits / "test.tsv")
    run("train", root, splits, base / "resume", 1, 32, 2, 8, .003, out / "last.bin")
    run("train", root, splits, out, 1, 32, 2, 8, .003, ok=False)
    (splits / "val.tsv").write_text((splits / "train.tsv").read_text())
    run("train", root, splits, base / "leak", 1, 32, 2, 8, .003, ok=False)
    (base / "broken.bin").write_bytes(b"PCBCNN01")
    run("detect", base / "broken.bin", root / "images/Missing_hole/01_sample.png", base / "bad.csv", ok=False)
print("CLI smoke tests passed: prepare/train/resume/detect/evaluate, grouped split, malformed checkpoint")
