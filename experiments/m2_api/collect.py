import base64, io, json, time, math, sys, fcntl
from pathlib import Path
import httpx
from PIL import Image, ImageOps
sys.path.insert(0,'m2')
from protocol import cards,message,sha,image_path,digest

out=Path('m2_api')
lib=cards()
rows=json.loads(Path('m2_api/inputs.json').read_text())
assert len(rows)==3255
model='gpt-6-luna'
base='https://api.opentech.top/v1'
def job(r,v):
    m=message(r,'M2',v,lib)
    t=m[0]['content'][-1]
    t['text']=t['text'].removesuffix('仅回答字母。')+'用0到100的整数表达更接近B组的程度。0表示完全偏向A，50表示无法区分，100表示完全偏向B。仅输出一个整数。'
    return digest([model,base,'jpeg320-v1',r['images'],m]),m

def encode(r,m):
    for part,i,h in zip(m[0]['content'][1::2],[r['id'],*r['refs']],r['images'],strict=True):
        assert sha(image_path(i))==h and part['type']=='image'
        buf=io.BytesIO()
        with Image.open(image_path(i)) as im:
            pic=ImageOps.pad(im.convert('RGB'),(320,320),Image.Resampling.BICUBIC)
            pic.info.clear()
            pic.save(buf,format='JPEG',quality=95)
        part.update(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()))
    return m

import re,threading,concurrent.futures
lock=threading.Lock()

def main():
    (out/"cache").mkdir(exist_ok=True,mode=0o700)
    config=Path('../api/api').read_text().strip().splitlines()
    idx=next(i for i,s in enumerate(config) if s.endswith(model))
    assert config[idx-1].endswith(base[:-3])
    token=config[idx+2].strip()
    ledger=(out/'attempts').open('a+')
    fcntl.flock(ledger,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ledger.seek(0)
    count=len(ledger.readlines())
    jobs={}
    for r in rows:
        for v in (0,1):
            k,m=job(r,v)
            if not (out/'cache'/f'{k}.json').exists():
                jobs[k]=(r,v,m)
    print('remaining',len(jobs),flush=True)
    def request(k):
        nonlocal count
        r,v,m=jobs[k]
        payload=dict(model=model,messages=encode(r,m),temperature=0,max_tokens=64,stream=False)
        for attempt in range(6):
            with lock:
                if count>=7050: raise RuntimeError('attempt cap')
                start=time.time()
                print(start,k,file=ledger,flush=True)
                count+=1
            try:
                res=client.post(base+'/chat/completions',headers={'Authorization':'Bearer '+token},json=payload)
                res.raise_for_status()
                raw=res.json()
                if raw['model']!=model: raise RuntimeError('model mismatch')
                ans=raw['choices'][0]['message']['content'].strip()
                if not re.fullmatch(r'100|[0-9]{1,2}',ans):raise ValueError('format')
                rec=dict(key=k,model=model,served=raw['model'],rev=v,usage=raw.get('usage'),b=int(ans),a=100-int(ans))
                tmp=out/'cache'/f'{k}.tmp'
                tmp.write_text(json.dumps(rec))
                tmp.replace(tmp.with_suffix('.json'))
                print('ok',count,round(time.time()-start,2),flush=True)
                return
            except (httpx.HTTPError,ValueError,KeyError,TypeError,AttributeError) as err:
                status=getattr(getattr(err,'response',None),'status_code',0)
                print('error',type(err).__name__,status,flush=True)
                if status and status<500 and status not in (429,408):raise
                time.sleep(max(10*2**attempt,60 if status==429 else 0,float(res.headers.get('retry-after',0)) if status else 0))
        raise RuntimeError('retry limit')
    with httpx.Client(proxy='http://127.0.0.1:27898',trust_env=False,timeout=120) as client:
        keys=list(jobs)
        if keys:request(keys.pop(0))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for i in range(0,len(keys),8):
                list(pool.map(request,keys[i:i+8]))
if __name__=='__main__':
    main()
