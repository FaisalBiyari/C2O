"""Diagnostic only: sampled stream intervals and CPU wall spans, no model changes."""
import json,os,time
from pathlib import Path
from contextlib import contextmanager
from collections import Counter
import torch
WORK=Path(os.environ['C2O_HISPARSE_STAGE6_WORK'])
EVERY=int(os.environ.get('PROFILE_EVERY','4'))
COUNTS=Counter(); RECORDS=[]; CURRENT=None

@contextmanager
def span(name):
    sample=CURRENT
    if sample is None:
        yield
        return
    start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
    stream=torch.cuda.current_stream();start.record(stream)
    t=time.perf_counter_ns()
    try: yield
    finally:
        wall_ms=(time.perf_counter_ns()-t)/1e6
        end.record(stream)
        sample['spans'].append((name,start,end,wall_ms))

@contextmanager
def call(layer,rows):
    global CURRENT
    if not (WORK/'PROFILE_ARMED').is_file():
        yield
        return
    if CURRENT is not None: raise RuntimeError('nested QSA profiling call')
    layer=str(layer);COUNTS[layer]+=1
    if (COUNTS[layer]-1)%EVERY:
        yield
        return
    if len(RECORDS)>=4096: raise RuntimeError('profile sample cap reached')
    sample=dict(layer=layer,rows=int(rows),ordinal=COUNTS[layer],spans=[])
    CURRENT=sample
    try:
        with span('qsa_total'): yield
    finally:
        CURRENT=None
        RECORDS.append(sample)

def details(**kwargs):
    if CURRENT is not None: CURRENT.update(kwargs)

def flush():
    if CURRENT is not None or (WORK/'PROFILE_ARMED').exists(): raise RuntimeError('profile still active')
    torch.cuda.synchronize()
    rank=int(torch.cuda.current_device());data=[]
    for r in RECORDS:
        d={k:v for k,v in r.items() if k not in ('spans','overlap_events')}
        if 'overlap_events' in r:
            anchor,sel_a,sel_b,pub_a,pub_b=r['overlap_events']
            sa,sb,pa,pb=(float(anchor.elapsed_time(x)) for x in (sel_a,sel_b,pub_a,pub_b))
            if not (0<=sa<=sb and 0<=pa<=pb):raise RuntimeError('invalid overlap event order')
            d['selection_interval_ms']=sb-sa;d['publication_interval_ms']=pb-pa
            d['overlap_interval_ms']=max(0.,min(sb,pb)-max(sa,pa))
        d['spans']=[dict(name=n,stream_ms=float(a.elapsed_time(b)),cpu_ms=float(t)) for n,a,b,t in r['spans']]
        data.append(d)
    (WORK/f'profile-rank-{rank}.json').write_text(json.dumps(dict(rank=rank,every=EVERY,counts=dict(COUNTS),samples=data))+'\n')
    RECORDS.clear()
    free,total=torch.cuda.mem_get_info()
    memory=dict(rank=rank,free_bytes=int(free),total_bytes=int(total),torch_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),torch_peak_reserved_bytes=int(torch.cuda.max_memory_reserved()))
    (WORK/f'memory-rank-{rank}.json').write_text(json.dumps(memory)+'\n')
    return dict(rank=rank,samples=len(data),layers=len(COUNTS),memory=memory)

class Stage8ProfileExtension:
    def c2o_stage8_profile_flush(self): return flush()
