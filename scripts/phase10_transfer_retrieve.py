from collections import Counter
import numpy as np
from skinguard.vision import get_embeddings, DINO_REVISION, WEIGHTS, PREPROCESS_VERSION
from skinguard.phase10_transfer.retrieval import combine, retrieve
from phase10_transfer_roles import PRIVATE, PUBLIC, freeze, fp, slot, load, Path
from phase7_common import sha, filehash


def build():
    root = Path(".runtime")
    checks = load(root / "models/encoder_checks.json")
    assert checks["dino_revision"] == DINO_REVISION and checks["weights"] == WEIGHTS
    assert checks["transform"] == PREPROCESS_VERSION
    identity = load(PRIVATE / "identity.json")
    slots = sorted(identity)
    matrices = []
    for kind in ("base", "second"):
        vectors = {slot(c): v for c, v in get_embeddings(root, kind)["values"].items()}
        matrices.append(np.stack([vectors[s] for s in slots]))
    z = combine(*matrices)
    pos = {s: i for i, s in enumerate(slots)}
    folds = []
    for f in range(4):
        directory = PRIVATE / str(f)
        roles = load(directory / "roles.json")
        lib = sorted(roles["library"])
        queries = sorted(roles["cal_scores"].keys() | roles["held_scores"].keys())
        sims = z[[pos[s] for s in queries]] @ z[[pos[s] for s in lib]].T
        rows = {s: retrieve(f, roles, identity, s, dict(zip(lib, row.tolist())))
                for s, row in zip(queries, sims)}
        freeze(directory / "retrieval.json", rows)
        folds.append(dict(fold=f, library=len(lib), queries=len(rows), retrieval=fp(rows),
                          roles=fp(roles), metadata=filehash(directory / "metadata.json")))
    freeze(PRIVATE / "vector_index.json", {s: [sha(x[i].tobytes()) for x in matrices]
                                           for i, s in enumerate(slots)})
    images = load(PRIVATE / "image_index.json")
    freeze(PUBLIC / "REFERENCE_MANIFEST.json", dict(
        folds=folds, image_hash=fp(images), modes=dict(Counter(v["mode"] for v in images.values())),
        vector_hash=filehash(PRIVATE / "vector_index.json"), identity=fp(identity),
        transform=PREPROCESS_VERSION, revision=DINO_REVISION, weights=WEIGHTS,
        label_source="Phase7 fit, PAD representative diagnosis cross-checked",
        policy="Raw F/D double L2 cosine, M1 B1 M2 B2, exclude all-view dHash distance <=4",
        code=filehash("src/skinguard/phase10_transfer/retrieval.py")))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    build()
