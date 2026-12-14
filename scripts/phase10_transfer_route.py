"""Build masks before held inference. Optional live R1-only subset worker."""
import argparse
import fcntl
from phase7_common import K
from phase10_transfer_roles import PRIVATE, PUBLIC, freeze, load, fp
from skinguard.phase10_transfer.routing import masks, selected_jobs


def prepare():
    params = load(PUBLIC/"CALIBRATION_PARAMS.json")["folds"]
    result = []
    for f,k in enumerate(K):
        folder = PRIVATE/str(f)
        scores = load(folder/"roles.json")["held_scores"]
        q = params[str(f)]["q30"]
        routes = masks({s:r["S04"] for s,r in scores.items()},q,k,f)
        freeze(folder/"routes.json",routes)
        result.append(dict(fold=f,q30=q,hash=fp(routes),cap=len(scores)//2,
                           counts={a:len(v) for a,v in routes.items()}))
    freeze(PUBLIC/"ROUTING_LOCK.json",dict(mode="uncertainty only, 56 unsupported",folds=result))
    return result


def live(name):
    import phase10_transfer_gpu as gpu
    if (PUBLIC/"RANKING_SEAL.json").exists():
        raise RuntimeError("Sealed")
    allowed = [set(load(PRIVATE/str(f)/"routes.json")[name]) for f in range(4)]
    source = gpu.tasks
    def routed(stage):
        yield from selected_jobs(source(stage),allowed)
    with (gpu.LOG/"mutex").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX | fcntl.LOCK_NB)
        hits = sum((gpu.LOG/f"held-{f}-{s}-R1.json").exists()
                   for f,slots in enumerate(allowed) for s in slots)
        gpu.tasks = routed
        try:
            if hits<sum(map(len,allowed)):
                gpu.run("held")
        finally:
            gpu.tasks = source
        print(dict(cache_hits=hits,writes=sum(map(len,allowed))-hits))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--route-only", choices=["U30","U30_cap","Boundary","Random"])
    args = parser.parse_args()
    prepare()
    if args.route_only:
        live(args.route_only)
