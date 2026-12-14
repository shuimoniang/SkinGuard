"""Trusted metadata projection and label-free image preparation."""
import csv
import hashlib
import io
from collections import defaultdict
from contextlib import ExitStack
from zipfile import ZipFile
from PIL import Image, ImageOps
from phase10_transfer_roles import PRIVATE, OLD, load, slot, freeze, fp, Path

ROOT = Path(".runtime")
META = Path("../Data/PAD-UFES-20/metadata.csv")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def project():
    from skinguard.data import LABELS
    groups = load(OLD / "components.json")
    images = load(ROOT / "data/image_audit.json")["images"]
    records = defaultdict(list)
    with META.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            key = sha(f"pad-v1:{row['patient_id']}:{row['lesion_id']}".encode())[:24]
            if slot(key) in groups:
                records[slot(key)].append(row)
    assert records.keys() == groups.keys()
    index = {}
    for s, rows in records.items():
        values = [images[r["img_id"]] for r in rows]
        index[s] = dict(cluster=groups[s], patient=fp(rows[0]["patient_id"]),
                        lesion=fp(rows[0]["lesion_id"]), exact=[v[1] for v in values],
                        dhash=[int(v[3], 16) for v in values], representative=min(v[0] for v in values))
    freeze(PRIVATE / "identity.json", index)
    for fold in range(4):
        directory = PRIVATE / str(fold)
        roles = load(directory / "roles.json")
        metadata = {}
        for s, y in roles["library"].items():
            rows = records[s]
            row = min(rows, key=lambda r: images[r["img_id"]][0])
            assert all(LABELS[r["diagnostic"]] == y for r in rows)
            tone = row["fitspatrick"].split(".")[0]
            metadata[s] = dict(diagnosis=row["diagnostic"],
                               biopsy={"True": "yes", "False": "no"}.get(row["biopsed"], "unknown"),
                               tone=tone if tone in list("123456") else "unknown")
        freeze(directory / "metadata.json", metadata)


def render(raw, target):
    with Image.open(io.BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        background = Image.new("RGB", image.size, "white")
        background.paste(image, mask=image.getchannel("A"))
        if target:
            w, h = background.size
            background = background.crop((.08*w, .08*h, .92*w, .92*h))
        limit = 512 if target else 384
        background.thumbnail((limit, limit), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        background.save(buf, "JPEG", quality=95 if target else 90)
        return buf.getvalue(), source.mode


def prepare_images():
    old = load(OLD / "images.json")
    identities = load(PRIVATE / "identity.json")
    directory = PRIVATE / "images"
    directory.mkdir(exist_ok=True)
    audit = {}
    archives = {}
    with ExitStack() as stack:
        for row in load(ROOT / "data/runtime.json"):
            s = slot(row["id"])
            if s not in old:
                continue
            path, member = row["source"]
            if path not in archives:
                archives[path] = stack.enter_context(ZipFile(path))
            raw = archives[path].read(member)
            assert sha(raw) == identities[s]["representative"] == row["file_hash"]
            assert old[s]["source"] == row["sha"]
            audit[s] = {}
            for kind in ("target", "ref"):
                data, mode = render(raw, kind == "target")
                dest = directory / f"{s}-{kind}.jpg"
                if dest.exists():
                    assert dest.read_bytes() == data
                else:
                    dest.write_bytes(data)
                audit[s][kind] = sha(data)
                audit[s]["mode"] = mode
    assert audit.keys() == old.keys()
    freeze(PRIVATE / "image_index.json", audit)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    project()
    prepare_images()
