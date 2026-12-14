"""Serialized offline worker. One BF16 model, optionally split across two devices."""
import fcntl
import os
import sys
import time
from datetime import datetime

from phase10_transfer_roles import PRIVATE, PUBLIC, OLD, load, freeze, fp
from phase7_common import filehash
from phase9_core import MODEL, now
from skinguard.phase10_transfer.prompts import request, score

LOG = PRIVATE / "receipts"
ARMS = ("Z0", "R1", "R2", "R3", "R4")


def tasks(stage):
    for f in range(4):
        folder = PRIVATE / str(f)
        roles, meta, refs = [load(folder / (k+".json")) for k in ("roles","metadata","retrieval")]
        manifest = load(PUBLIC / "REFERENCE_MANIFEST.json")["folds"][f]
        assert fp(roles) == manifest["roles"] and fp(refs) == manifest["retrieval"]
        assert filehash(folder / "metadata.json") == manifest["metadata"]
        keys = sorted(roles["held_scores" if stage == "held" else "cal_scores"], key=lambda s: fp([20261213,f,s]))
        if stage == "preflight":
            keys = keys[:6]
        for s in keys:
            for arm in (("legacy","R1","repeat","reverse","R3","R4","Z0","R2") if stage=="preflight" else ARMS):
                yield f, s, arm, roles, meta, refs[s]


def inputs(job, proc, identity, index):
    from PIL import Image
    f, s, arm, roles, meta, row = job
    if arm == "legacy":
        p = OLD / (s+".jpg")
        assert filehash(p) == load(OLD / "images.json")[s]["jpeg"]
        return load(OLD / "gpu0.meta")["prompts"], [Image.open(p).convert("RGB")], [filehash(p)]
    prompts = []
    for swap in (False, True):
        texts, images = request(f, roles, identity, meta, s, row,
                                "R1" if arm in ("repeat","reverse") else arm, swap, arm=="reverse")
        content = []
        for t in texts[:-1]:
            content.extend([dict(type="text",text=t),dict(type="image")])
        content.append(dict(type="text",text=texts[-1]))
        prompts.append(proc.apply_chat_template([dict(role="user",content=content)], tokenize=False,
                       add_generation_prompt=True,enable_thinking=False))
    ims, hashes = [], []
    for key, kind in images:
        tag = "ref" if kind=="gray" else kind
        p = PRIVATE / "images" / f"{key}-{tag}.jpg"
        assert filehash(p) == index[key][tag]
        im = Image.open(p).convert("RGB")
        if kind=="gray":
            im = Image.new("RGB", im.size, "gray")
        ims.append(im)
        hashes.append(fp([kind, index[key][tag], im.size]))
    return prompts, ims, hashes


def run(stage):
    assert stage in ("preflight","cal","held")
    lock = load(PUBLIC / "PROTOCOL_LOCK.json")
    assert all(filehash(p)==h for p,h in lock["code"].items())
    assert filehash(PUBLIC / "REFERENCE_MANIFEST.json")==lock["manifest"]
    if stage != "preflight":
        assert load(PUBLIC / "PREFLIGHT.json")["passed"]
    if stage == "held":
        assert load(PUBLIC / "CALIBRATION_PARAMS.json")["complete"]
    import torch
    import transformers as tf
    old = load(OLD / "gpu0.meta")
    assert (tf.__version__,torch.__version__)==(old["tf"],old["torch"])
    devices = torch.cuda.device_count()
    assert devices in (1,2)
    start = time.time()
    previous = sum(load(p)["gpu_seconds"] for p in LOG.glob("*.end"))
    assert len(list(LOG.glob("*.worker"))) == len(list(LOG.glob("*.end")))
    count = 2*len(list(LOG.glob("*.started")))
    def check():
        if (count+2>16000 or time.time()+60>=datetime.fromisoformat(lock["stop"]).timestamp()
                or previous+devices*(time.time()-start+60)>=32*3600):
            raise RuntimeError("Budget exhausted")
    check()
    base = LOG / str(time.time_ns())
    freeze(base.with_suffix(".worker"),dict(stage=stage,at=now(),devices=os.environ["CUDA_VISIBLE_DEVICES"]))
    try:
        proc = tf.AutoProcessor.from_pretrained(MODEL,local_files_only=True)
        tok = proc.tokenizer
        tok.padding_side="left"
        ids = old["ids"]
        opts = dict(device_map="cuda:0") if devices==1 else dict(
            device_map="auto",max_memory={0:"11GiB",1:"11GiB","cpu":"0GiB"})
        model = tf.Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL,dtype=torch.bfloat16,local_files_only=True,**opts).eval()
        assert all(p.is_cuda for p in model.parameters())
        index, identity = [load(PRIVATE / (k+".json")) for k in ("image_index","identity")]
        manifest = load(PUBLIC / "REFERENCE_MANIFEST.json")
        assert fp(index)==manifest["image_hash"] and fp(identity)==manifest["identity"]
        with torch.inference_mode():
            for job in tasks(stage):
                f,s,arm = job[:3]
                prompts, ims, hashes = inputs(job,proc,identity,index)
                key = fp([fp(lock),f,s,arm,prompts,hashes])
                dest = LOG / f"{stage}-{f}-{s}-{arm}.json"
                if dest.exists():
                    assert load(dest)["key"]==key
                    continue
                for prompt in prompts:
                    enc = lambda t: tok.encode(t,add_special_tokens=False)
                    assert all(enc(prompt+a)==enc(prompt)+[i] for a,i in zip("AB",ids))
                x = proc(text=prompts, images=ims*2, padding=True, return_tensors="pt")
                grid = x.image_grid_thw.tolist()
                assert len(grid)==2*len(ims) and grid[:len(ims)]==grid[len(ims):]
                for j,im in enumerate(ims):
                    expected = proc.image_processor(images=[im],return_tensors="pt").image_grid_thw.tolist()[0]
                    assert grid[j]==expected
                assert (x.input_ids==tok.convert_tokens_to_ids("<|image_pad|>")).sum().item()==sum(
                    a*b*c for a,b,c in grid)//proc.image_processor.merge_size**2
                x = x.to("cuda:0")
                check()
                tries = len(list(LOG.glob(dest.stem+".*.started")))
                if tries>=3:
                    raise RuntimeError("Retry limit")
                freeze(LOG / f"{dest.stem}.{tries}.started",dict(key=key,at=now(),count=2))
                count += 2
                t = time.time()
                logits = model(**x,use_cache=False,logits_to_keep=1).logits[:,-1,ids].float().cpu().tolist()
                freeze(dest,dict(key=key,at=now(),logits=logits,score=score(*logits),grid=grid,
                                 seconds=time.time()-t,tokens=x.attention_mask.sum(1).tolist(),
                                 peak=[torch.cuda.max_memory_allocated(i) for i in range(devices)],
                                 images=hashes,prompts=prompts,fold=f,slot=s,arm=arm))
                del x
                if count%40==0:
                    print(count,now(),flush=True)
    finally:
        freeze(base.with_suffix(".end"),dict(at=now(),gpu_seconds=devices*(time.time()-start),count=count))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    LOG.mkdir(exist_ok=True)
    with (LOG / "mutex").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(sys.argv[1])
