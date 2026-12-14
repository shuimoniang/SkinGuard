"""Strict projection of library annotations into multimodal inputs."""
import math
from .retrieval import validate

OPTIONS = ("additional review for possible missed malignancy is warranted by the visible evidence.",
           "visible evidence does not particularly support missed malignancy.")
COMMON = ("Assess visible morphology, borders and pigmentation. Benign lesions may also be "
          "pigmented. Do not decide malignancy by color darkness alone. Do not infer biopsy, "
          "history or other unseen clinical findings. ")


def annotation(meta, label, sim, number):
    if (set(meta) != {"diagnosis", "biopsy", "tone"}
            or meta["diagnosis"] not in {"BCC", "MEL", "SCC", "ACK", "NEV", "SEK"}
            or meta["biopsy"] not in {"yes", "no", "unknown"}
            or meta["tone"] not in {*"123456", "unknown"}
            or not math.isfinite(sim)):
        raise ValueError("Unauthorized metadata")
    name = ("BENIGN", "MALIGNANT")[label]
    return (f"Reference {number}. Cosine similarity: {sim:.3f}. Dataset label: {name}. "
            f"Diagnosis: {meta['diagnosis']}. Biopsy recorded: {meta['biopsy']}. "
            f"Fitzpatrick: {meta['tone']}.")


def request(fold, roles, identity, metadata, query, row, arm, swap, reverse=False):
    if set(metadata) != roles["library"].keys() or arm not in ("Z0", "R1", "R2", "R3", "R4"):
        raise ValueError("Bad library or arm")
    refs = row["R2" if arm == "R2" else "R1"]
    validate(fold, roles, identity, query, refs)
    if [roles["library"][s] for s in refs] != [1, 0, 1, 0]:
        raise ValueError("Bad reference order")
    text, images = [], []
    hint = ""
    if arm != "Z0":
        hint = ("Compare with the available reference examples. Examples are not evidence "
                "of the target's true diagnosis. ")
        for i in (range(3, -1, -1) if reverse else range(4)):
            s = refs[i]
            t = refs[i ^ 1] if arm == "R4" else s
            text.append(annotation(metadata[t], roles["library"][t], row["similarities"][s], len(text)+1))
            images.append((s, "gray" if arm == "R3" else "ref"))
    text.append("Target lesion photograph. True diagnosis unknown.")
    images.append((query, "target"))
    text.append(f"{hint}{COMMON}A: {OPTIONS[int(swap)]} B: {OPTIONS[1-int(swap)]} "
                "These are comparative research labels, not a clinical diagnosis. Select A or B.")
    return text, images


def score(forward, swapped):
    a, b = forward
    c, d = swapped
    if not all(map(math.isfinite, (a, b, c, d))):
        raise ValueError("Invalid logits")
    return ((a-b)+(d-c))/2
