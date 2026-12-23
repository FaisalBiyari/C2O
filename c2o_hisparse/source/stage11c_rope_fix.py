"""Qualified RoPE callable, importable by spawned engine/worker processes."""
import copy, sys, math, json, pickle
from pathlib import Path
SOURCE=Path(__file__).resolve().parent/'source/vllm'
TARGET=524288
BOUNDARY=262144
BOUNDARY_WAVE='512k_boundary_C1'
def require(ok,msg):
    if not ok:
        raise RuntimeError('STAGE11C_ROPE: '+str(msg))

def is_parser_discovery_config(hf_config):
    """The HF parser invokes overrides on a dummy config to discover model_type.

    Only accept the exact empty-architecture sentinel from the actual parser's
    dummy_config call site. A real malformed model config still fails closed.
    The frame walk also covers C2O's composed draft override wrapper.
    """
    if getattr(hf_config, 'architectures', None) != ['']:
        return False
    parser = (SOURCE/'transformers_utils/config.py').resolve()
    frame = sys._getframe(1)
    try:
        while frame is not None:
            if (frame.f_code.co_name == 'parse'
                    and Path(frame.f_code.co_filename).resolve() == parser
                    and frame.f_locals.get('dummy_config') is hf_config):
                return True
            frame = frame.f_back
        return False
    finally:
        del frame

def apply_512k_override(hf_config):
    """Top-level callable: C2O composes it into the draft config too.

    The draft has already undergone SpeculativeConfig.hf_config_override.
    Keep its existing default RoPE rather than silently applying target YaRN.
    """
    # Run discovery handling before accessing nested model fields. The parser
    # needs only model_type here; do not modify the dummy config at all.
    if is_parser_discovery_config(hf_config):
        print('STAGE11C_ROPE_V3_PARSER_DISCOVERY=PASS UNCHANGED=YES',flush=True)
        return hf_config
    architectures = set(getattr(hf_config, 'architectures', ()) or ())
    require(architectures in ({'Qwen4ExpForConditionalGeneration'}, {'Qwen4ExpMTP'}),
            'unexpected architecture: '+str(architectures))
    from vllm.transformers_utils.config import get_hf_text_config
    cfg = get_hf_text_config(hf_config)
    require(int(cfg.max_position_embeddings) in (BOUNDARY, TARGET),
            'unexpected original position capacity')
    params = copy.deepcopy(cfg.rope_parameters)
    require(isinstance(params,dict) and params.get('mrope_section')==[11,11,10]
            and params.get('mrope_interleaved') is True
            and params.get('partial_rotary_factor')==.25
            and params.get('rope_theta')==10000000,
            'unexpected existing rotary geometry: '+str(params))
    if 'Qwen4ExpMTP' in architectures:
        require(params.get('rope_type','default')=='default',
                'unexpected draft RoPE; refusing to change frequencies')
    else:
        require(params.get('rope_type','default') in ('default','yarn'),
                'unexpected target RoPE')
        params.update(dict(rope_type='yarn',factor=2.,
                           original_max_position_embeddings=BOUNDARY))
        cfg.rope_parameters=params
    cfg.max_position_embeddings=TARGET
    return hf_config

def validate_resolved(rows):
    require(set(rows)=={'target','mtp'}, 'resolved model coverage')
    for name,r in rows.items():
        require(r['model_max_len']==TARGET and r['max_position_embeddings']==TARGET,
                'resolved context mismatch '+name)
        require(r['callable_override'] is True and r['uses_mrope'] is True,
                'resolved callable or MRoPE missing '+name)
        require(r['architectures']==(['Qwen4ExpMTP'] if name=='mtp' else ['Qwen4ExpForConditionalGeneration']),
                'resolved model architecture mismatch '+name)
        rp=r['rope_parameters']
        require(rp.get('mrope_section')==[11,11,10] and rp.get('mrope_interleaved') is True
                and rp.get('partial_rotary_factor')==.25 and rp.get('rope_theta')==10000000,
                'resolved rotary geometry changed '+name)
        if name=='target':
            require(rp.get('rope_type')=='yarn' and rp.get('factor')==2.
                    and rp.get('original_max_position_embeddings')==BOUNDARY,
                    'target YaRN changed')
        else:
            require(rp.get('rope_type','default')=='default', 'MTP RoPE changed')
    return rows

def audit_resolved(llm, work):
    cfg=llm.llm_engine.vllm_config
    draft=cfg.speculative_config.draft_model_config
    require(draft is not None and cfg.speculative_config.num_speculative_tokens==2,
            'MTP2 draft not configured')
    rows={}
    for name,mc in (('target',cfg.model_config),('mtp',draft)):
        hc=mc.hf_text_config
        rows[name]=dict(model_max_len=int(mc.max_model_len),
                        max_position_embeddings=int(hc.max_position_embeddings),
                        rope_parameters=copy.deepcopy(hc.rope_parameters),
                        architectures=list(mc.hf_config.architectures),
                        uses_mrope=bool(mc.uses_mrope),
                        callable_override=callable(mc.hf_overrides))
    (work/'rope-live-config.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    validate_resolved(rows)
    print('STAGE11C_LIVE_V2_RESOLVED_ROPE=PASS TARGET=524288 MTP=524288 MTP2=YES',flush=True)

def validate_boundary(record, require_pass=True):
    n=TARGET-64
    pages=(n+399)//400
    require(record['status'] in (('PASS',) if require_pass else ('PENDING','PASS'))
            and record['prompt_tokens']==n and record['generated_tokens']==16,
            'C1 report geometry')
    w=record['wave']; c=record['case']; steps=record['steps']
    require(w['name']==c['case']==BOUNDARY_WAVE and c['index']==0 and w['requests']==1
            and c['prompt_tokens']==n and c['cached_tokens']==0 and w['cached_tokens']==[0],
            'C1 cold request mismatch')
    require(len(c['output_token_ids'])==16 and all(type(t) is int and t>=0 for t in c['output_token_ids']),
            'C1 output tokens missing')
    require(len(c['top_logprobs'])==16 and all(p and all(math.isfinite(v) for v in p.values()) for p in c['top_logprobs']),
            'C1 nonfinite or missing log probabilities')
    require(w['max_running']==w['max_scheduled']==1 and w['preemptions']==0
            and w['peak_active_prompt_tokens']==n and w['peak_unique_qsa_pages']>=pages,
            'C1 full history or zero-preemption gate failed')
    require(len(w['free_hbm_bytes_by_rank'])==8 and min(w['free_hbm_bytes_by_rank'])>=4*2**30,
            'C1 post-wave HBM reserve')
    lookups=w['lookups']; chunks=w['prefill_chunks']
    require(lookups and chunks, 'C1 missing prefix/prefill traces')
    rid=lookups[-1]['request_id']
    require(all(x['request_id']==rid and x['matched_tokens']==0 and x['prompt_tokens']==n
                and x['input_sha256']==c['input_sha256'] for x in lookups), 'C1 lookup mismatch')
    end=0; prev=-1
    for ch in chunks:
        require(ch['request_id']==rid and ch['prompt_tokens']==n and ch['seq']>prev
                and ch['start']==end and ch['start']<ch['end']<=n
                and ch['scheduled']>=ch['end']-ch['start'], 'C1 noncontiguous or invalid prefill trace')
        end=ch['end']; prev=ch['seq']
    require(end==n and any(x['end']>BOUNDARY for x in chunks), 'C1 did not prefill past 256K')
    require(steps and all(x['running']==x['scheduled']==1 and not x['preemptions']
                and set(x['requests'])=={rid} for x in steps), 'C1 scheduler trace coverage')
    seq=[x['seq'] for x in steps]
    require(seq==sorted(set(seq)) and set(x['seq'] for x in chunks)<=set(seq), 'C1 trace sequence mismatch')
    decoded=[x for x in steps if x['requests'][rid]['computed']>=n and x['requests'][rid]['scheduled']>0]
    require(decoded and all(x['requests'][rid]['prompt']==n and x['requests'][rid]['qsa_pages']>=pages
                           and x['unique_pages'][5]>=pages for x in decoded), 'C1 full-history decode missing')
    return len(decoded)
