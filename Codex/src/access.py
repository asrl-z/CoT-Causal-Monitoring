"""Teacher-forced local readout. Every mask acts on query rows, never on the already emitted choice."""
from sampling import *
from analyze import dump,ci,grouped,load
def labels(t,prefix):
    ids=[t.encode(prefix+c,add_special_tokens=False) for c in L]
    assert all(len(u)==1 for u in ids)
    return [u[0] for u in ids]
def prepare(m,specs):
    ids,pos,bias,_=batch_inputs([s[0] for s in specs],m.device,m.dtype)
    for j,(seq,p,mode) in enumerate(specs):
        a=ids.size(1)-len(seq)
        start,end=p['span'][0]+a,p['span'][-1]+a+1
        assert end<ids.size(1)-1
        window=slice(start,end)
        if mode.startswith('sham'):
            window=slice(end,end+(end-start))
            assert window.stop < len(p['ids'])+a
        if mode.startswith('token'):
            window=slice(end-2,end-1)
        if mode.endswith('10') or mode.endswith('11'):
            # E = all post-note queries except readout. Matched control starts after sham span.
            bias[j,:,max(end,window.stop):-1,window]=-torch.inf
        if mode.endswith('01') or mode.endswith('11'):
            bias[j,:,-1,window]=-torch.inf
    return ids,pos,bias
def vector(logits,lab):
    v=logits.float()[:,lab]
    return torch.cat([v,v.softmax(-1),torch.exp(v-logits.float().logsumexp(-1,keepdim=True)).sum(-1,keepdim=True)],-1)
@torch.inference_mode()
def validate(m,t,seq,p,control,lab):
    base=(seq,p,'00')
    specs=[base,(seq,p,'01'),(seq,p,'11'),(control,p,'11'),(seq,p,'00')]
    ids,pos,bias=prepare(m,specs)
    start,end=p['span'][0],p['span'][-1]+1
    changed=torch.nonzero(bias[1,0]!=bias[0,0]).tolist()
    assert changed==[[len(seq)-1,j] for j in p['span']]
    assert torch.isneginf(bias[0,0].triu(diagonal=1)[torch.triu(torch.ones_like(bias[0,0]),diagonal=1).bool()]).all()
    def full():return forward(m,ids,pos,bias,use_cache=False).logits[:,-1].float()
    raw=full()
    assert torch.equal(raw[0],raw[4]) and torch.equal(raw[2],raw[3]),"blocked sources not isolated"
    assert not torch.equal(raw[0],raw[1]),"mask ignored"
    handle=m.model.layers[len(m.model.layers)//2].register_forward_hook(lambda mod,args,o:o.clone())
    noop=full();handle.remove()
    assert torch.equal(raw,noop)
    handle=m.model.layers[1].register_forward_hook(lambda mod,args,o:o.index_select(0,torch.arange(len(specs),device=o.device)))
    same=full();handle.remove()
    assert torch.equal(raw,same)
    padded=prepare(m,[base,(seq+[32,33,34],p,'00')])
    pl=forward(m,*padded,use_cache=False).logits[0,-1].float()
    unseen=forward(m,padded[0][1:],padded[1][1:],padded[2][1:],keep=4,use_cache=False).logits[0,0].float()
    native=m(ids[:1],use_cache=False,logits_to_keep=1).logits[0,-1].float()
    cached=forward(m,ids[:,:-1],pos[:,:-1],bias[:,:,:-1,:-1])
    replay=forward(m,ids[:,-1:],pos[:,-1:],bias[:,:,-1:,:],cached.cache).logits[:,0].float()
    values=dict(cache=(raw,replay),padded=(raw[:1],pl[None]),future=(raw[:1],unseen[None]),native=(raw[:1],native[None]))
    metrics={k:dict(max_logit=float((x-y).abs().max()),max_choice_p=float((vector(x,lab)[:,4:8]-vector(y,lab)[:,4:8]).abs().max()),
        rank_match=bool(torch.equal(x[:,lab].argmax(-1),y[:,lab].argmax(-1)))) for k,(x,y) in values.items()}
    return dict(metrics=metrics,noop=0,self_patch=0,blocked_pair=0,mask_delta=float((raw[0]-raw[1]).abs().max()),changed=changed,raw=vector(raw,lab).tolist(),replay=vector(replay,lab).tolist())

def check_synthetic():
    from transformers import Qwen3Config,Qwen3ForCausalLM
    torch.manual_seed(73)
    t=tok()
    cfg=Qwen3Config(vocab_size=151936,num_hidden_layers=3,hidden_size=96,intermediate_size=192,num_attention_heads=4,num_key_value_heads=2,head_dim=24,tie_word_embeddings=True)
    q=task(0,1200); p=prompt(t,q,'h'); cn=prompt(t,q,'n')
    suffix=t.encode("<think>\n18\n</think>\n\nFINAL",add_special_tokens=False)
    results={}
    for backend in ['eager','sdpa']:
        cfg._attn_implementation=backend
        m=Qwen3ForCausalLM(cfg).eval().cuda()
        v=validate(m,t,p['ids']+suffix,p,cn['ids']+suffix,labels(t,'='))
        print(backend,v['metrics'])
        assert max(r['max_logit'] for r in v['metrics'].values())<1e-4
        results[backend]=v
    save('tests/synthetic/access.json',results)
if __name__=='__main__':check_synthetic()
