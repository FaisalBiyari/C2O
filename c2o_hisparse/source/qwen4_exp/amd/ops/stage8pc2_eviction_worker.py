"""Read-only checks immediately around the real worker reset, before CoW/forward."""
import json,os
from pathlib import Path
from vllm.v1.core.stage7c_pool import EXPECTED, require


def before_reset(ids):
    if os.environ.get('STAGE8PC2_EVICTION')!='1':return None
    import torch
    from . import stage7_host as host
    from .stage8pc2_worker import versions
    work=Path(os.environ['C2O_HISPARSE_STAGE6_WORK'])
    row=json.loads((work/'pc2-eviction-step.json').read_text())
    require(sorted(set(ids))==row['zeros'],'D2 scheduler/worker zero-list mismatch')
    pg=row['sample']
    if pg is None:return None
    require(pg in ids and pg>0 and set(host.STATES)==EXPECTED,'D2 sample ownership')
    old=[]
    for name,s in sorted(host.STATES.items()):
        require(s.pending is None and s.overlap is None and pg<s.pages,'D2 pending transaction')
        count=int(versions(s,pg).ne(0).sum().item())
        tags=int(((s.pf_tags>=pg*s.page)&(s.pf_tags<(pg+1)*s.page)).sum().item()) if s.pf_cache is not None else 0
        require(count>0,'D2 evicted cached page has no initialized rows')
        old.append(dict(layer=name,old_rows=count,old_prefill_tags=tags))
    return row,old


def after_reset(ticket):
    if ticket is None:return
    import torch
    from . import stage7_host as host
    from .stage8pc2_worker import versions
    row,old=ticket;pg=row['sample']
    for x in old:
        s=host.STATES[x['layer']]
        require(not bool(versions(s,pg).ne(0).any().item()),'D2 stale version after recycle')
        if s.pf_cache is not None:
            require(not bool(((s.pf_tags>=pg*s.page)&(s.pf_tags<(pg+1)*s.page)).any().item()),'D2 stale prefill tag after recycle')
    rank=int(torch.cuda.current_device())
    result=dict(seq=row['seq'],phase=row['phase'],page=pg,rank=rank,layers=old,versions_zero=True,prefill_tags_clear=True)
    work=Path(os.environ['C2O_HISPARSE_STAGE6_WORK'])
    with (work/f'pc2-recycle-rank-{rank}.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
