"""Post-ranking, pre-outcome private structured review examples. No retries."""
import fcntl
import json
import os
import time
from datetime import datetime
from phase10_transfer_gpu import LOG, MODEL, inputs, load, now, filehash, freeze, PRIVATE, PUBLIC, fp

INSTRUCTION = ("Describe the target only for a blinded research review. Compare morphology with references. "
    "Never diagnose, invent history, infer an unseen finding or give numerical estimates. "
    "Output only one short JSON object with keys visual_observations, supporting_cues, counter_cues, "
    "conflict_flag, unknown_limitations, review_summary. conflict_flag is boolean. Other values must "
    "be concise strings. State uncertainties. No identifiers or markdown.")
FIELDS = {"visual_observations","supporting_cues","counter_cues","conflict_flag","unknown_limitations","review_summary"}


def run():
    assert not (PUBLIC/"MAIN_COMPARISON.csv").exists()
    seal = load(PUBLIC/"RANKING_SEAL.json")
    ranks = [PRIVATE/str(f)/"rank.json" for f in range(4)]
    before = [filehash(p) for p in ranks]
    assert [fp(load(p)) for p in ranks]==seal["hashes"]
    lock = load(PUBLIC/"PROTOCOL_LOCK.json")
    previous = sum(load(p)["gpu_seconds"] for p in LOG.glob("*.end"))
    used = sum(load(p)["count"] for p in LOG.glob("*.started"))
    assert used+12<=16000 and previous+1800<32*3600
    assert time.time()+900<datetime.fromisoformat(lock["stop"]).timestamp()
    import torch
    import transformers as tf
    folder = PRIVATE/"brief"
    folder.mkdir(exist_ok=True)
    start = time.time()
    devices = torch.cuda.device_count()
    assert devices in (1,2)
    freeze(folder/"start.json",dict(at=now(),devices=os.environ["CUDA_VISIBLE_DEVICES"],code=filehash(__file__)))
    params = dict(device_map="cuda:0") if devices==1 else dict(device_map="auto",
                  max_memory={0:"11GiB",1:"11GiB","cpu":"0GiB"})
    proc = tf.AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    model = tf.Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,dtype=torch.bfloat16,
                local_files_only=True,**params).eval()
    identity = load(PRIVATE/"identity.json")
    index = load(PRIVATE/"image_index.json")
    valid = total = generated = tokens = 0
    with torch.inference_mode():
        for f,path in enumerate(ranks):
            pack = load(path)
            base = PRIVATE/str(f)
            roles,meta,refs = [load(base/(k+".json")) for k in ("roles","metadata","retrieval")]
            for j,s in enumerate(pack["queues"]["T05"][:3]):
                assert time.time()-start<810
                job = (f,s,"R1",roles,meta,refs[s])
                prompts,ims,hashes = inputs(job,proc,identity,index)
                prompt = prompts[0].split("Compare with the available reference examples.")[0]
                prompt += INSTRUCTION+"<|im_end|>"+prompts[0].split("<|im_end|>",1)[1]
                assert prompt.count("<|image_pad|>")==5
                x = proc(text=[prompt],images=ims,return_tensors="pt").to("cuda:0")
                freeze(folder/f"{f}-{j}.started",dict(at=now(),slot=s,prompt=prompt,images=hashes))
                total += 1
                out = model.generate(**x,max_new_tokens=220,do_sample=False)
                suffix = out[0,x.input_ids.shape[1]:]
                generated += len(suffix)
                tokens += x.input_ids.shape[1]
                raw = proc.tokenizer.decode(suffix,skip_special_tokens=True)
                brief = None
                try:
                    parsed = json.loads(raw)
                    if (isinstance(parsed,dict) and set(parsed)==FIELDS and type(parsed["conflict_flag"]) is bool
                        and all(isinstance(parsed[k],str) and parsed[k].strip() and not any(c.isdigit() for c in parsed[k])
                                for k in FIELDS-{"conflict_flag"})):
                        brief = dict(parsed,reference_ids=refs[s]["R1"],rank=j+1,score=pack["scores"]["T05"][s])
                        valid += 1
                except ValueError:
                    pass
                freeze(folder/f"{f}-{j}.json",dict(at=now(),raw=raw,validated=brief,generated=len(suffix)))
    assert before==[filehash(p) for p in ranks]
    freeze(PUBLIC/"BRIEF_AUDIT.json",dict(at=now(),count=total,valid=valid,ranking_unchanged=True,
           inputs=tokens,decoder_tokens=generated,gpu_seconds=devices*(time.time()-start),
           cumulative_prompts=used+total,status="STRUCTURE_ONLY" if valid==12 else "NOT_EVALUATED"))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    with (LOG/"mutex").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
