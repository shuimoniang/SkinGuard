import pytest

from skinguard.phase10_transfer.prompts import request, score
from skinguard.phase10_transfer.retrieval import validate, retrieve


@pytest.fixture
def sample():
    ids = {s: dict(cluster=s, patient=s, lesion=s, representative=s, exact=[s],
                   dhash=[255 << (i*8)]) for i, s in enumerate("qabcdefg")}
    roles = dict(fold=0, cal_scores={"q": {}}, held_scores={}, library=dict(a=1,b=0,c=1,d=0,e=0,f=1))
    meta = {s: dict(diagnosis="MEL" if y else "NEV", tone="unknown", biopsy="no")
            for s, y in roles["library"].items()}
    row = retrieve(0, roles, ids, "q", {s: 1-i/10 for i,s in enumerate("abcdef")})
    return 0, roles, ids, meta, "q", row


def test_controls(sample):
    t, images = request(*sample, "R1", False)
    assert images == [(s,"ref") for s in "abcd"] + [("q","target")]
    assert request(*sample, "R3", False)[0] == t
    assert request(*sample, "R4", False)[1] == images
    assert "BENIGN" in request(*sample, "R4", False)[0][0]
    assert request(*sample, "Z0", True)[1] == images[-1:]
    assert request(*sample, "R1", True)[0][:-1] == t[:-1]
    assert score([3,1], [0,4]) == 3


@pytest.mark.parametrize("key", ["cluster","patient","lesion","exact","dhash","representative"])
def test_identity_rejected(sample, key):
    sample[2]["a"][key] = sample[2]["q"][key]
    with pytest.raises(ValueError):
        request(*sample, "R1", False)


def test_scope(sample):
    _, roles, ids, meta, q, row = sample
    for f, refs in [(1,"abcd"), (0,"qbcd"), (0,"gbcd"), (0,"abad")]:
        with pytest.raises(ValueError):
            validate(f, roles, ids, q, refs)
    meta["a"]["patient"] = "forbidden"
    with pytest.raises(ValueError):
        request(*sample, "R1", False)
    roles["library"]["a"] = None
    with pytest.raises(ValueError):
        validate(0, roles, ids, q, row["R1"])


def test_route_only_spy():
    from skinguard.phase10_transfer.routing import masks, selected_jobs, replay
    scores = dict(a=.1,b=.2,c=.49,d=.51,e=.9,f=.8)
    routes = masks(scores,.021,1,0)
    assert set(routes["U30"])=={"c","d"}
    assert {len(v) for v in routes.values()}=={2}
    jobs = [(0,s,a) for s in scores for a in ("Z0","R1","R2","R3","R4")]
    calls = []
    for job in selected_jobs(jobs,[routes["U30"]]):
        calls.append(job)
    assert calls==[(0,"c","R1"),(0,"d","R1")]
    reads = []
    output = replay(scores,routes["U30"],lambda s:reads.append(s) or .7)
    assert reads==["c","d"] and output["a"]==.1 and output["c"]==.7


def test_fusion_roundtrip():
    from skinguard.phase10_transfer.fusion import fit, apply
    x = [[.1,5],[.2,5],[.8,5],[.9,5]]
    head = fit(x,[0,0,1,1])
    values = apply(head,x)
    assert values[0]<values[1]<0<values[2]<values[3]
    assert head["scale"][1]==1


def test_weighted_curves_against_sklearn():
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score
    from skinguard.phase10_transfer.statistics import draw_weights, weighted_curves
    x = np.array([1,2,2,4,4,2,0])
    y = np.array([1,1,0,1,0,1,0])
    weights = draw_weights(list("aabcdee"),np.random.default_rng(44),50)
    assert np.array_equal(weights[:,0],weights[:,1])
    ap,auc = weighted_curves(y,x,weights)
    for i,w in enumerate(weights):
        if len(set(y[w>0]))<2:
            assert np.isnan(auc[i])
            continue
        assert ap[i]==pytest.approx(average_precision_score(y,x,sample_weight=w))
        assert auc[i]==pytest.approx(roc_auc_score(y,x,sample_weight=w))


def test_preflight_rejects_wrong_cache(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import sys
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import phase10_transfer_preflight as pre
    for name in ("PUBLIC","OLD","LOG"):
        monkeypatch.setattr(pre,name,tmp_path)
    for name in ("PROTOCOL_LOCK","signal"):
        (tmp_path/(name+".json")).write_text("{}")
    monkeypatch.setattr(pre,"tasks",lambda stage:[(1,"q","R1")])
    data = dict(prompts=["A","B"],images=["digest"],key=pre.fp([pre.fp({}),0,"q","R1",["A","B"],["digest"]]))
    (tmp_path/"preflight-1-q-R1.json").write_text(json.dumps(data))
    with pytest.raises(AssertionError):
        pre.audit()


def test_optional_projection(sample,monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from phase10_optional import optional_request
    for a,n in [("R5",5),("R6",1),("R7",5)]:
        text,images = optional_request(*sample,a,False)
        assert len(images)==n and images[-1]==("q","target")
        if a=="R7":
            assert all("Diagnosis" not in t and "similarity" not in t for t in text)
        if a=="R6":
            assert text[0].count("Dataset label")==4
