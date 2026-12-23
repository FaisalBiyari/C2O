"""Stage12 measured memory gates and per-layer NUMA replanning."""
import json,os,re,time,math,hashlib
from pathlib import Path
GIB=1<<30
CHUNK=256<<20
LAYERS=sorted({f'language_model.model.layers.{i}.self_attn.attn' for i in range(3,48,4)}|{'mtp.layers.48.self_attn.attn'})
LOCAL=(2,2,3,3,6,6,7,7)
PARTNER=(0,0,1,1,5,5,4,4)

class Stage12Fault(RuntimeError):
    def __init__(self,code,message,details=None):
        self.code=code;self.raw_message=message;self.details=details or {}
        super().__init__('STAGE12['+code+']: '+message)
    def __reduce__(self):
        return (type(self),(self.code,self.raw_message,self.details))

def atomic(path,data):
    path=Path(path);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        f.write(json.dumps(data,indent=2,allow_nan=False)+'\n');f.flush()
    tmp.replace(path)

def fault(code,message,**details):
    path=os.environ.get('C2O_HISPARSE_STAGE6_WORK')
    if path:
        try:atomic(Path(path)/f'fault-{os.getpid()}-{time.time_ns()}.json',dict(code=code,message=message,details=details,pid=os.getpid(),time=time.time()))
        except OSError:pass
    raise Stage12Fault(code,message,details)

def require(ok,msg):
    if not ok:raise RuntimeError('CAPACITY: '+str(msg))

def geometry(c,profile='standard'):
    require(c in (16,20,25,30,32),'unqualified cohort')
    require(profile in ('standard','compact'),'unqualified profile')
    historical=c*1314+64
    counts=[8*c]*4+[4*c,historical]
    bpb=[4915200]*3+[409600,29120,332800]
    arena=[((n+1)*b+4095)//4096*4096 for n,b in zip(counts,bpb)]
    rows=(historical+1)*400;segments=(rows*1024+CHUNK-1)//CHUNK
    hot=8192 if profile=='standard' else 6160
    pf=65536 if profile=='standard' else 32768
    native_per_layer=rows*4+c*(16*hot+8*32768+8*6153)+segments*8
    torch_per_layer=c*hot*1024+8*c*6153+8*c+4+16400*1024+pf*1036
    pool_device_bytes=13*(native_per_layer+torch_per_layer)
    return dict(pool_device_bytes=pool_device_bytes,concurrency=c,context=524288,prompt_tokens=524224,counts=counts,total=1+sum(counts),
                rows=rows,segments=segments,host_pool_bytes=segments*CHUNK,host_bytes=segments*CHUNK*104,
                arena_bytes=sum(arena),arena_groups=arena,hot=hot,pf_cap=pf,group_slots=1,
                batch=16384,prefill=min(800,(16384//c//400)*400),profile=profile,
                ple_bytes=102400491520,reserve_bytes=4*GIB)

def config():return json.loads((Path(os.environ['C2O_HISPARSE_STAGE6_WORK'])/'capacity-config.json').read_text())
def read(path,default=None):
    try:return Path(path).read_text().strip()
    except OSError:return default

def psi():
    result={}
    for line in (read('/proc/pressure/memory','') or '').splitlines():
        words=line.split();result[words[0]]={k:float(v) for k,v in (x.split('=') for x in words[1:])}
    return result

def memory_snapshot():
    text=read('/proc/meminfo','');vals={m[1]:int(m[2])*1024 for m in re.finditer(r'^(\w+):\s+(\d+) kB',text,re.M)}
    require('MemAvailable' in vals,'missing physical memory accounting')
    limits=[dict(kind='MemAvailable',bytes=vals['MemAvailable'])];groups=[]
    overcommit=read('/proc/sys/vm/overcommit_memory','unknown')
    if overcommit=='2':limits.append(dict(kind='strict_commit',bytes=max(0,vals['CommitLimit']-vals['Committed_AS'])))
    group=next((x.split(':',2)[2] for x in (read('/proc/self/cgroup','') or '').splitlines() if x.startswith('0::')),None)
    root=Path('/sys/fs/cgroup')
    if group is not None:
        p=root/group.lstrip('/')
        while p.is_relative_to(root):
            maximum=read(p/'memory.max');current=read(p/'memory.current')
            if maximum is not None and current is not None:
                row=dict(path=str(p),maximum=maximum,current=int(current),high=read(p/'memory.high'),events=read(p/'memory.events'))
                groups.append(row)
                if maximum!='max':limits.append(dict(kind='cgroup:'+str(p),bytes=max(0,int(maximum)-int(current))))
            if p==root:break
            p=p.parent
    nodes={}
    for i in range(8):
        raw=read(f'/sys/devices/system/node/node{i}/meminfo','')
        data={m[1]:int(m[2])*1024 for m in re.finditer(r'Node \d+ (\S+):\s+(\d+) kB',raw)}
        if 'MemTotal' not in data:continue
        clean=max(0,data.get('Active(file)',0)+data.get('Inactive(file)',0)-data.get('Dirty',0)-data.get('Writeback',0))
        nodes[i]=dict(total=data['MemTotal'],free=data['MemFree'],clean_file_estimate=clean,reclaimable_slab=data.get('SReclaimable',0),values=data)
    return dict(time=time.time(),pid=os.getpid(),meminfo=vals,effective_available=min(x['bytes'] for x in limits),limits=limits,cgroups=groups,overcommit=overcommit,pressure=psi(),nodes=nodes)

def mem_available():return memory_snapshot()['effective_available']

def allocation_gate(work,g,remaining,tag,fixture=False,force_review=False):
    work=Path(work);snap=memory_snapshot();statefile=work/'memory-policy.json'
    state=json.loads(statefile.read_text()) if statefile.exists() else dict(reserve_gib=96,transitions=[],initial_swap_bytes=snap['meminfo'].get('SwapTotal',0)-snap['meminfo'].get('SwapFree',0))
    reserve=64 if fixture else state['reserve_gib'];need=remaining+reserve*GIB
    decision=dict(tag=tag,remaining_host_bytes=remaining,required_bytes=need,reserve_gib=reserve,snapshot=snap,pass_gate=snap['effective_available']>=need)
    atomic(work/f'memory-gate-{tag}.json',decision)
    if (snap['effective_available']<need or force_review) and reserve==96 and not fixture:
        # Conditional relaxation, only with measured space for ALL outstanding
        # host registration and a stable 64 GiB reserve. Never make it smaller.
        probes=[snap]
        for _ in range(2):time.sleep(2);probes.append(memory_snapshot())
        available=[x['effective_available'] for x in probes]
        swap=[x['meminfo'].get('SwapTotal',0)-x['meminfo'].get('SwapFree',0) for x in probes]
        stable=min(available)>=remaining+64*GIB and available[-1]>=available[0]-2*GIB
        calm=all(x['pressure'].get('full',{}).get('avg10',100.)<1.0 for x in probes)
        calm=calm and max(swap)-state['initial_swap_bytes']<=256*(1<<20)
        atomic(work/f'reserve-review-{tag}.json',dict(snapshots=probes,stable=stable,calm=calm,remaining=remaining))
        if stable and calm:
            state['reserve_gib']=64;state['transitions'].append(dict(time=time.time(),tag=tag,from_gib=96,to_gib=64,effective_available=available[-1]))
            snap=probes[-1];reserve=64;decision.update(required_bytes=remaining+64*GIB,reserve_gib=64,snapshot=snap,pass_gate=True)
            atomic(work/f'memory-gate-{tag}.json',decision)
            print('STAGE12_RESERVE_ADJUSTED',json.dumps(dict(reserve_gib=64,remaining_gib=remaining/GIB,available_gib=snap['effective_available']/GIB)),flush=True)
    atomic(statefile,state)
    if snap['effective_available']<remaining+reserve*GIB:
        fault('RAM_GATE','Insufficient effective available memory after model load/reclaim',tag=tag,remaining_bytes=remaining,reserve_gib=reserve,snapshot=snap)
    return snap,reserve

def plan_from_snapshot(g,names,snap,reserve_gib,existing=None):
    # Budget is a per-node estimate, not a registration-success guarantee.
    nodes={int(k):v for k,v in snap['nodes'].items()};require(set(nodes)==set(range(8)),'eight NUMA nodes required')
    floor=max(8*GIB,(reserve_gib*GIB)//8)
    budget={i:max(0,min(x['total']-floor,x['free']+x['clean_file_estimate']+x['reclaimable_slab']-floor)) for i,x in nodes.items()}
    left={i:b//CHUNK for i,b in budget.items()};initial=dict(left);poolplan=dict(existing or {});need={i:0 for i in range(8)}
    for layer in names:
        for rank in range(8):
            key=f'{rank}:{layer}';seg=[]
            for _ in range(g['segments']):
                choices=[i for i in range((rank//4)*4,(rank//4+1)*4) if left[i]>0 and (not seg or i!=seg[-1])]
                if not choices:raise Stage12Fault('NUMA_PLAN','No feasible same-socket alternating-segment assignment',dict(layer=layer,rank=rank,remaining_segments=left,node_budgets=budget))
                target=max(choices,key=lambda i:(left[i]/max(1,initial[i]),i==LOCAL[rank],i==PARTNER[rank]))
                seg.append(target);left[target]-=1;need[target]+=CHUNK
            poolplan[key]=seg
    return dict(geometry=g,nodes=nodes,node_budget_bytes=budget,remaining_bytes_by_node=need,pools=poolplan,fixture=names==['capacity_fixture'],reserve_gib=reserve_gib,time=time.time())

def make_plan(work,g,fixture=False):
    names=['capacity_fixture'] if fixture else LAYERS
    snap,reserve=allocation_gate(work,g,len(names)*8*g['host_pool_bytes'],'fixture' if fixture else 'initial',fixture)
    plan=plan_from_snapshot(g,names,snap,reserve);atomic(Path(work)/'numa-plan.json',plan);return plan

def plan_round(work,g,index):
    require(0<=index<len(LAYERS),'allocation round out of bounds')
    path=Path(work)/'numa-plan.json';old=json.loads(path.read_text()) if path.exists() else {'pools':{}}
    allocated={f'{r}:{l}' for l in LAYERS[:index] for r in range(8)}
    existing={k:v for k,v in old['pools'].items() if k in allocated}
    require(set(existing)==allocated,'prior allocation plan missing')
    remaining_names=LAYERS[index:];remaining=len(remaining_names)*8*g['host_pool_bytes']
    snap,reserve=allocation_gate(work,g,remaining,f'round-{index:02d}')
    try:plan=plan_from_snapshot(g,remaining_names,snap,reserve,existing)
    except Stage12Fault as e:
        if e.code!='NUMA_PLAN' or reserve!=96:raise
        atomic(Path(work)/f'planner-review-{index:02d}.json',dict(error=str(e),details=e.details))
        snap,adjusted=allocation_gate(work,g,remaining,f'node-review-{index:02d}',force_review=True)
        if adjusted!=64:raise
        reserve=adjusted;plan=plan_from_snapshot(g,remaining_names,snap,reserve,existing)
    plan['round']=index;plan['committed_layers']=LAYERS[:index]
    atomic(Path(work)/f'numa-plan-round-{index:02d}.json',plan);atomic(path,plan)
    return plan

def pool_create(lib,rank,pci,rows,handle,name):
    work=Path(os.environ['C2O_HISPARSE_STAGE6_WORK']);plan=json.loads((work/'numa-plan.json').read_text())
    nodes=plan['pools'][f'{rank}:{name}']
    require(len(nodes)==(rows*1024+CHUNK-1)//CHUNK,'NUMA plan segment mismatch')
    old=os.environ.get('CAMPAIGN_POOL_NODES');os.environ['CAMPAIGN_POOL_NODES']=','.join(map(str,nodes))
    try:return lib.stage6_create(rank,pci,rows,handle)
    finally:
        if old is None:os.environ.pop('CAMPAIGN_POOL_NODES',None)
        else:os.environ['CAMPAIGN_POOL_NODES']=old

def locality_level(host,wrong,cross,max_segment,allow_flexible=True):
    if max_segment<=16*(1<<20) and wrong*100<=host and cross*200<=host:return 'exact' if wrong==0 else 'balanced'
    if allow_flexible and max_segment<=64*(1<<20) and wrong*20<=host and cross*100<=host:return 'flexible'
    return 'reject'

def validate_numa(rows,g,layers=None):
    layers=LAYERS if layers is None else layers
    require(len(rows)==8 and sorted(x['rank'] for x in rows)==list(range(8)),'NUMA rank coverage')
    host=wrong=cross=0;maximum=0;actual={i:0 for i in range(8)}
    for x in rows:
        require(len(x['pools'])==len(layers) and {p['layer'] for p in x['pools']}==set(layers),'NUMA layer coverage')
        for p in x['pools']:
            require(p['numa_host_bytes']==g['host_pool_bytes'],'NUMA size mismatch')
            require(sum(p['numa_bytes_by_node'].values())==p['numa_host_bytes'],'NUMA incomplete byte coverage')
            parts=p['numa_chunk_placement'];require(len(parts)==g['segments'],'NUMA segment coverage')
            derived={i:0 for i in range(8)};dw=dc=dm=0
            for i,z in enumerate(parts):
                require(z['chunk']==i and z['intended']//4==x['rank']//4,'NUMA segment identity')
                got={int(k):v for k,v in z['actual'].items()};require(all(0<=k<8 and type(v) is int and v>=0 for k,v in got.items()) and sum(got.values())==CHUNK,'NUMA segment accounting')
                spill=CHUNK-got.get(z['intended'],0);remote=sum(v for k,v in got.items() if k//4!=z['intended']//4)
                require(spill==z['misplaced_bytes'] and remote==z['cross_socket_bytes'],'NUMA segment drift report')
                dw+=spill;dc+=remote;dm=max(dm,spill)
                for k,v in got.items():derived[k]+=v
            require({k:v for k,v in derived.items() if v}=={int(k):v for k,v in p['numa_bytes_by_node'].items() if v},'NUMA pool/segment totals differ')
            require(dw==p['numa_misplaced_bytes'] and dc==p['numa_cross_socket_bytes'] and dm==p['numa_max_segment_drift'],'NUMA pool drift differs')
            host+=p['numa_host_bytes'];wrong+=p['numa_misplaced_bytes'];cross+=p['numa_cross_socket_bytes'];maximum=max(maximum,p['numa_max_segment_drift'])
            for node,b in p['numa_bytes_by_node'].items():actual[int(node)]+=b
    level=locality_level(host,wrong,cross,maximum)
    result=dict(host_bytes=host,misplaced_bytes=wrong,cross_socket_bytes=cross,max_segment_drift=maximum,locality=level,exact=wrong==0,actual_bytes_by_node=actual)
    if level=='reject':fault('NUMA_LOCALITY','Aggregate locality exceeds flexible budget',**result)
    return result

def request_reclaim(work):
    work=Path(work);nonce=config()['control_nonce'];request=dict(nonce=nonce,time=time.time(),kind='drop_clean_pagecache')
    atomic(work/'reclaim-request.json',request);end=time.monotonic()+300
    while not (work/'reclaim-response.json').exists():
        if time.monotonic()>end:fault('CONTROL_TIMEOUT','No reclaim response from supervisor')
        time.sleep(.25)
    result=json.loads((work/'reclaim-response.json').read_text());require(result['nonce']==nonce,'reclaim response identity')
    if result['status']=='ERROR':fault('CONTROL_ERROR','Controlled reclaim failed',response=result)
    return result
