"""Fold-local retrieval. Inputs contain no query outcomes."""
import hashlib
import math
import random

import numpy as np


def normalize(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Invalid embedding")
    return matrix / norm


def combine(f, d):
    return normalize(np.column_stack((normalize(f), normalize(d))))


def conflict(a, b):
    return (any(a[k] == b[k] for k in ("cluster", "patient", "lesion", "representative"))
            or bool(set(a["exact"]).intersection(b["exact"]))
            or any((x ^ y).bit_count() <= 4 for x in a["dhash"] for y in b["dhash"]))


def validate(fold, roles, identity, query, refs):
    if fold != roles["fold"] or query not in roles["cal_scores"].keys() | roles["held_scores"].keys():
        raise ValueError("Unauthorized query")
    if len(refs) != 4:
        raise ValueError("Four references required")
    seen = [query]
    for s in refs:
        if s not in roles["library"] or roles["library"][s] not in (0, 1):
            raise ValueError("Unauthorized reference")
        if any(conflict(identity[s], identity[t]) for t in seen):
            raise ValueError("Identity overlap")
        seen.append(s)


def retrieve(fold, roles, identity, query, sims):
    y = roles["library"]
    if sims.keys() != y.keys() or not all(math.isfinite(v) for v in sims.values()):
        raise ValueError("Wrong library")
    def digest(value):
        return hashlib.sha256(f"20261213/{fold}/{query}/{value}".encode()).digest()
    ranked = sorted(y, key=lambda s: (-sims[s], digest(s)))
    random_order = sorted(y)
    random.Random(int.from_bytes(digest("R2"), "big")).shuffle(random_order)

    def choose(order, classes):
        selected = []
        for label in classes:
            for s in order:
                if label is not None and y[s] != label:
                    continue
                if not any(conflict(identity[s], identity[t]) for t in [query, *selected]):
                    selected.append(s)
                    break
        validate(fold, roles, identity, query, selected)
        return selected

    balanced = [1, 0, 1, 0]
    real = choose(ranked, balanced)
    control = choose(random_order, balanced)
    top = choose(ranked, [None]*4)
    weights = [math.exp(10*sims[s]) for s in top]
    return dict(R1=real, R2=control, top=top, similarities={s: sims[s] for s in set(real+control+top)},
                K0=sum(y[s]*w for s, w in zip(top, weights))/sum(weights),
                K1=[sims[s] for s in real])
