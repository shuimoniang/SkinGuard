"""Selective replay and pre-inference selection, with no VLM dependency."""
import hashlib


def masks(scores, q30, k, fold):
    def tie(s, name):
        return hashlib.sha256(f"20261213/{fold}/{name}/{s}".encode()).digest()

    dist = {s: abs(p-.5) for s,p in scores.items()}
    triggers = sorted((s for s in scores if dist[s]<=q30), key=lambda s:(dist[s],tie(s,"q30")))
    capped = triggers[:len(scores)//2]
    ordered = sorted(scores,key=lambda s:(-scores[s],tie(s,"base")))
    boundary = (scores[ordered[k-1]]+scores[ordered[k]])/2
    near = sorted(scores,key=lambda s:(abs(scores[s]-boundary),tie(s,"edge")))
    random = sorted(scores,key=lambda s:tie(s,"random"))
    return dict(U30=triggers,U30_cap=capped,Boundary=near[:len(capped)],Random=random[:len(capped)])


def selected_jobs(jobs, allowed):
    for job in jobs:
        f,s,a = job[:3]
        if a=="R1" and s in allowed[f]:
            yield job


def replay(numeric, mask, get_fused):
    if not set(mask)<=numeric.keys() or len(set(mask))!=len(mask):
        raise ValueError("Bad mask")
    return {s:get_fused(s) if s in mask else p for s,p in numeric.items()}
