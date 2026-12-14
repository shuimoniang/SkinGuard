"""Aggregate locked evaluation, costs, secondary safety checks and development decision."""
from collections import Counter
from datetime import datetime
import csv
import numpy as np
from phase10_transfer_evaluate import table, sealed
from phase10_transfer_roles import PUBLIC, PRIVATE, load, fp, freeze
from phase7_common import K, filehash


def rows(name):
    with (PUBLIC/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def costs():
    folder = PRIVATE/"receipts"
    brief = load(PUBLIC/"BRIEF_AUDIT.json")
    workers = sorted(folder.glob("*.worker"))
    stages = []
    all_costs = []
    total = 0
    for i,p in enumerate(workers):
        info,end = load(p),load(p.with_suffix(".end"))
        stage = info["stage"]
        n = end["count"]-total
        total += n
        stages.append(dict(stage=("extra_" if i>=3 else "")+stage,start=info["at"],end=end["at"],
                           prompts=n,gpu_seconds=end["gpu_seconds"]))
    stages.append(dict(stage="brief",start=load(PRIVATE/"brief/start.json")["at"],end=brief["at"],
                       prompts=brief["count"],gpu_seconds=brief["gpu_seconds"]))
    table("ALL_WORKERS",stages)
    assert sum(load(p)["count"] for p in folder.glob("*.started"))==total==15520
    for stage in ("preflight","cal","held"):
        records = {}
        for p in sorted(folder.glob(stage+"-*.json")):
            r = load(p)
            assert load(p.with_suffix(".0.started"))["key"]==r["key"]
            records.setdefault(r["arm"],[]).append(r)
        for a,group in records.items():
            sides = [(x-y,w-z) for (x,y),(z,w) in (r["logits"] for r in group)]
            all_costs.append(dict(stage=stage,signal=a,queries=len(group),forwards=2*len(group),
              cache_hits=0,reference_images=sum(len(r["images"])-1 for r in group),
              tokens=sum(sum(r["tokens"]) for r in group),forward_wall_s=sum(r["seconds"] for r in group),
              peak_device_bytes=max(max(r["peak"]) for r in group),ab_corr=np.corrcoef(np.array(sides).T)[0,1]))
    assert sum(r["forwards"] for r in all_costs)==total
    table("ALL_SIGNAL_COSTS",all_costs)
    protocol = load(PUBLIC/"PROTOCOL_LOCK.json")
    gpu = sum(r["gpu_seconds"] for r in stages)
    assert gpu<32*3600 and total+brief["count"]<=16000 and brief["at"]<protocol["stop"]
    budget = dict(gpu_hours=gpu/3600,ab_forwards=total,brief_prompts=brief["count"],
                  decoder_tokens=brief["decoder_tokens"],total_prompts=total+brief["count"],
                  wall_to_last_inference_s=(datetime.fromisoformat(brief["at"])-datetime.fromisoformat(protocol["start"])).total_seconds(),
                  retries=0,external_api=0,simulated_routing=True)
    freeze(PUBLIC/"BUDGET.json",budget)
    return all_costs


def decide():
    packs = sealed()
    main = {r["arm"]:r for r in rows("MAIN_COMPARISON")}
    pairs = {(r["arm"],r["ref"]):r for r in rows("PAIRWISE")}
    h = {a:int(r["hits"]) for a,r in main.items()}
    assert all(h[a]==v for a,v in load(PUBLIC/"BASELINE_REPRODUCTION.json")["hits"].items())
    checks = {}
    def gate(name,v,threshold):
        checks[name] = dict(value=v,minimum=threshold,status="PASS" if v>=threshold else "FAIL")
    gate("H1.single_hits",h["T03"]-h["T02"],2)
    gate("H1.single_ap",float(pairs["T03","T02"]["ap_delta"]),-.02)
    for a in ("T04","T06","T07","T08","T09a","T09b"):
        gate("H1.delta_"+a,h["T05"]-h[a],3 if a=="T04" else 2)
    gate("H1.best_knn",h["T05"]-max(h["T09a"],h["T09b"]),2)
    assert load(PUBLIC/"PREFLIGHT.json")["passed"]
    assert load(PUBLIC/"HELD_AUDIT.json")["unique_requests"]==4730
    assert all(int(r["changed_vs_R1"])>0 for r in rows("SIGNAL_DIAGNOSTICS") if r["arm"]!="R1")
    assert (PUBLIC/"verification.txt").read_text().count("Independent verification passed")==2
    gate("H1.complete_T05",sum(len(p["scores"]["T05"]) for p in packs),590)
    checks["H1.integrity"] = dict(status="PASS",evidence=["ROLE_AUDIT.json","HELD_AUDIT.json",
        "REFERENCE_MANIFEST.json","RANKING_SEAL.json","SIGNAL_DIAGNOSTICS.csv","verification.txt"])
    gate("H2.hits",h["T05"],50)
    for a,t in dict(V05=3,V04=4,V01=6,V00=1,T01=3).items():
        gate("H2.delta_"+a,h["T05"]-h[a],t)
    for a in ("V01","T04"):
        p = pairs["T05",a]
        d = [int(p[f"fold{i}"]) for i in range(4)]
        gate("H2.nonnegative_folds_"+a,sum(v>=0 for v in d),3)
        gate("H2.worst_fold_"+a,min(d),-1)
        gate("H2.ap_"+a,float(p["ap_delta"]),-.02)
    assert len(load(PRIVATE/"paired_changes.json"))==22
    groups = {(r["arm"],r["group"]):r for r in rows("SKIN_GROUP_SUMMARY")}
    alerts = []
    for g in ("I–II","III–IV","V–VI","unknown"):
        t = groups["T05",g]
        if int(t["fn"])<5:
            alerts.append(g+" NOT_SUPPORTED")
        for ref in ("V01","T04","V05"):
            delta = int(t["hits"])-int(groups[ref,g]["hits"])
            if delta<0:
                alerts.append(f"{g} vs {ref} {delta}")
    checks["H2.safety_accounting"] = dict(status="PASS",alerts=alerts,
        evidence=["BUDGET.json","SKIN_GROUP_SUMMARY.csv","PAIRWISE.csv"])
    result = {g:all(r["status"]=="PASS" for k,r in checks.items() if k.startswith(g)) for g in ("H1","H2")}
    ci = all(float(pairs["T05",a]["capture_low"])>0 for a in ("T04","V01"))
    if all(result.values()):
        decision = "ADOPT_CORE_DEV" if ci else "ADOPT_CORE_DEV_WITH_UNCERTAINTY"
    elif h["M03"]>h["V05"] or h["T05"]>h["V05"] or any(result.values()):
        decision = "PROMISING_NOT_READY"
    else:
        decision = "KEEP_OLD"
    freeze(PUBLIC/"FINAL_DECISION.json",dict(primary="T05",decision=decision,checks=checks,
           passed=result,both_ci_lower_positive=ci,adopt=False,
           reason="T05 ties V05, trails gray references, and ties mismatched references. Secondary M03 reaches 50 using one image. Retain frozen baseline.",
           brief="NOT_EVALUATED",fairness="NOT_SUPPORTED for V–VI",clinical_use=False))


def plot(cost):
    import matplotlib.pyplot as plt
    m = {r["arm"]:int(r["hits"]) for r in rows("MAIN_COMPARISON")}
    fig,axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    a,b,c,d = axes.flat
    arms = ["V01","V05","T04","T05","T06","T07","T08","M03"]
    palette = ["#126e76" if k=="T05" else "#8798ac" for k in arms]
    bars = a.bar(arms,[m[k] for k in arms],color=palette)
    a.bar_label(bars)
    a.axhline(50,color="#b55b22",ls="--")
    a.set(ylim=(0,56),title="Captured misses / 81 at 117 reviews")
    for j,(ref,color) in enumerate(zip(["V01","T04","V05"],["#8798ac","#126e76","#b55b22"])):
        p = next(r for r in rows("PAIRWISE") if r["arm"]=="T05" and r["ref"]==ref)
        b.bar(np.arange(4)+(j-1)*.23,[int(p[f"fold{i}"]) for i in range(4)],.23,label=ref,color=color)
    b.set(xticks=range(4),xlabel="Fold",title="T05 minus comparator (cases)")
    b.axhline(0,c="black",lw=.6)
    b.legend(ncol=3)
    for k in ["V01","V05","T04","T05","M03"]:
        q = [r for r in rows("K_CURVES") if r["arm"]==k]
        c.plot([int(r["k"]) for r in q],[int(r["hits"]) for r in q],marker=".",label=k)
    c.legend(ncol=3)
    c.set(xlabel="Reviews",title="Captured misses by review capacity")
    for i,(k,s) in enumerate(zip(["T01","T04","T05","T06","T07","T08","M03"],[None,"Z0","R1","R2","R3","R4","Z0"])):
        x = sum(r["tokens"] for r in cost if r["stage"]=="held" and r["signal"]==s)/1e6
        d.scatter(x,m[k],color="#126e76")
        d.annotate(k,(x,m[k]),xytext=(-27 if k=="T08" else 4,4),textcoords="offset points")
    d.set(xlabel="Held VLM input tokens (millions)",title="Captured misses and inference cost",xlim=(-.1,1.55),ylim=(41,52))
    fig.savefig(PUBLIC/"comparison.png",dpi=160)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    data = costs()
    decide()
    plot(data)
