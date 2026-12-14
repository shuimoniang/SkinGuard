"""Audit only the training-side calibration panel."""
import numpy as np
from phase10_transfer_gpu import LOG, tasks, score, OLD, load, fp, PUBLIC, freeze


def audit():
    lock = load(PUBLIC / "PROTOCOL_LOCK.json")
    old = load(OLD / "signal.json")
    cases = {}
    maxima = []
    tokens = []
    for f,s,arm,*_ in tasks("preflight"):
        row = load(LOG / f"preflight-{f}-{s}-{arm}.json")
        assert row["key"] == fp([fp(lock), f,s,arm,row["prompts"],row["images"]])
        assert row["score"] == score(*row["logits"])
        assert len(row["grid"]) == (2 if arm in ("legacy","Z0") else 10)
        cases.setdefault((f,s),{})[arm] = row
        maxima.append(row["peak"])
        tokens.extend(row["tokens"])
    assert len(cases)==24
    sides = []
    for rows in cases.values():
        real = rows["R1"]
        assert real["prompts"] == rows["R3"]["prompts"] == rows["repeat"]["prompts"]
        assert real["grid"] == rows["R3"]["grid"]
        assert real["images"] == rows["R4"]["images"] == rows["repeat"]["images"]
        assert real["images"][:-1] == rows["reverse"]["images"][:-1][::-1]
        assert all(real["images"][-1] == r["images"][-1] for a,r in rows.items() if a!="legacy")
        (a,b),(c,d) = real["logits"]
        sides.append((a-b,d-c))
    def diff(arm):
        return np.abs([r["R1"]["score"]-r[arm]["score"] for r in cases.values()])
    legacy = max(abs(r["legacy"]["score"]-old[s]) for (_,s),r in cases.items())
    repeat = float(max(diff("repeat")))
    corr = float(np.corrcoef(np.array(sides).T)[0,1])
    reverse = float(np.corrcoef([[r[k]["score"] for r in cases.values()] for k in ("R1","reverse")])[0,1])
    changed = {k:int(sum(diff(k)>0)) for k in ("R2","R3","R4")}
    passed = legacy<=1 and repeat<=1 and min(changed.values())>0
    freeze(PUBLIC / "PREFLIGHT.json", dict(passed=passed, queries=24, physical_sequences=len(tokens),
           max_legacy_delta=legacy,max_repeat_delta=repeat,ab_corr=corr,reference_reverse_corr=reverse,
           exploratory_order_target=min(corr,reverse)>=.7,changed=changed,
           tokens=sum(tokens),max_tokens=max(tokens),peak_bytes=np.max(maxima,axis=0).tolist()))
    if not passed:
        raise RuntimeError("Preflight failed")


if __name__=="__main__":
    assert __debug__
    audit()
