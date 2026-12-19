from pathlib import Path
import sys
sys.path.insert(0,str(Path('../architecture-replay/scripts').resolve()))
import v6_mm_input as old
from v6_mm_input import MODEL,REV,sha,digest,key,image_path
RUN = REPORT = Path("m2")
old.BASE=Path("../architecture-replay/.runtime/v6_p0_9b")
old.CARDS=Path("SkinGuard/knowledge_lab_20261217/contrasts.psv")
cards=old.cards
ARMS=['C','two','M2']

def message(r,arm,rev,library):
    m=old.message(r,"M2",rev,library)
    t=m[0]['content'][-1]
    task=t['text'].removeprefix(old.text(r,'M2',library))
    if arm=='C':
        t['text']=task
    if arm=='M2':
        evidence=''.join(f"知识卡{k}：{library[k]['compare']} {library[k]['question']}" for k in r['cards'])
        t['text']=evidence+t['text'].removeprefix(old.evidence(r,'M2',library))
    return m
