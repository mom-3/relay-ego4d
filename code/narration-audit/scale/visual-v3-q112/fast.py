import torch, os, time, json, math, types, collections
from torch.nn import functional as F
attn_info={}
def instrument():
    original=F.scaled_dot_product_attention
    def spy(q,k,v,*a,**kw):
        sig=str((tuple(q.shape),tuple(k.shape),str(q.dtype),kw.get('is_causal'),kw.get('enable_gqa'),kw.get('attn_mask') is not None))
        if len(attn_info)<10:attn_info[sig]=attn_info.get(sig,0)+1
        return original(q,k,v,*a,**kw)
    F.scaled_dot_product_attention=spy
def report(prof,name):
    events=prof.events()
    tot=collections.defaultdict(float); counts=collections.Counter()
    for e in events:
        if e.device_type==torch.autograd.DeviceType.CUDA:
            tot[e.name]+=e.time_range.elapsed_us()
            counts[e.name]+=1
    with open(name+'.ops','w') as out:
        out.write(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=55,max_name_column_width=85))
        out.write(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=40,max_name_column_width=85))
    with open(name+'.kernels','w') as out:
        for k,v in sorted(tot.items(),key=lambda a:-a[1]):print(round(v/1000,4),counts[k],k,file=out)
    print('TRACE',name,len(events),sum(counts.values()),sum(tot.values())/1000)
    prof.export_chrome_trace(name+'.json.gz')
def audit(writer,mm,getgpu,arg):
    sub={k:getgpu(x[:1792*2] if k=='pixel_values_videos' else x[:2]) for k,x in mm.items()}
    with torch.autocast('cuda',dtype=torch.bfloat16):
        result=torch._dynamo.explain(writer)(**sub,use_cache=False)
    print('DYNAMO',result.graph_count,result.graph_break_count,result.op_count)
    for r in result.break_reasons:print('BREAK',r.reason[:260],[(os.path.basename(t.filename),t.lineno,t.name) for t in r.user_stack[-3:]])
def install(writer,reader,mem,arg):
    if arg.opt!="base":
        enable_rope_cache(writer)
    if arg.opt not in ("base","stable","strict","mlp"):
        # Writer outputs only use non-padding tokens. For right-padding, causality excludes all future pads.
        old=writer.language_model.forward
        def causal(*args,**kw):
            assert kw.get("position_ids") is not None
            kw["attention_mask"]=None
            return old(*args,**kw)
        writer.language_model.forward=causal
    if arg.opt=='base' and not arg.audit:instrument()
    if arg.opt=='both':replace_vis(writer)
    if arg.no_reader_ckpt: reader.gradient_checkpointing_disable()
    if arg.fast_loss:
        import video_memory.phase4_v2_gradcache_train as t
        def ce(hidden,labels,head):
            targets=labels[:,1:]
            valid=targets.ne(-100)
            return F.cross_entropy(head(hidden[:,:-1][valid]).float(),targets[valid])
        t.response_cross_entropy=ce
    if arg.opt=="mlp":
        fn=torch.compile(type(writer.language_model.layers[0].mlp).forward,dynamic=True,fullgraph=True,options={"emulate_precision_casts":True})
        for layer in writer.language_model.layers:
            layer.mlp.forward=types.MethodType(fn,layer.mlp)
    if arg.opt=='strict':
        replace_text(writer,torch.compile(masked_block,dynamic=True,fullgraph=True,options={"emulate_precision_casts":True}),masked=True)
    if arg.opt in ['compile' ,'manual','both']:
        replace_text(writer,torch.compile(block,dynamic=True,fullgraph=True) if arg.opt!='manual' else block)

# Explicit BF16 GEMM operands, FP32 residual stream, same Qwen3-VL text equations.
def norm(x,w):
    f=x.float()
    return (f*torch.rsqrt(f.square().mean(-1,keepdim=True)+1e-6)).to(x.dtype)*w
def rotate(q,w,cos,sin):
    q=norm(q,w)
    l,r=q.chunk(2,-1)
    return (q*cos+torch.cat((-r,l),-1)*sin).bfloat16()
def block(x,cos,sin,wn,wq,wk,wv,wqn,wkn,wo,wp,wg,wu,wd):
    # Assumes unpadded independent Writer chunks, dropout=0, self-attention and no KV cache.
    b,t,d=x.shape
    z=norm(x,wn).bfloat16()
    cos=cos.unsqueeze(2)
    sin=sin.unsqueeze(2)
    q=rotate(F.linear(z,wq).view(b,t,16,128),wqn,cos,sin)
    k=rotate(F.linear(z,wk).view(b,t,8,128),wkn,cos,sin)
    v=F.linear(z,wv).view(b,t,8,128)
    h=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),is_causal=True,enable_gqa=True)
    x=x+F.linear(h.transpose(1,2).reshape(b,t,d),wo)
    z=norm(x,wp).bfloat16()
    return x+F.linear(F.silu(F.linear(z,wg))*F.linear(z,wu),wd)
def replace_text(writer,fn,masked=False):
    def forward(self,hidden_states,position_embeddings,attention_mask=None,**kw):
        s,m=self.self_attn,self.mlp
        assert (masked or attention_mask is None) and s.attention_dropout==0 and kw.get('cache') is None
        args=(hidden_states,*position_embeddings,self.input_layernorm.weight,s.q_proj.weight,s.k_proj.weight,s.v_proj.weight,
                  s.q_norm.weight,s.k_norm.weight,s.o_proj.weight,self.post_attention_layernorm.weight,
                  m.gate_proj.weight,m.up_proj.weight,m.down_proj.weight)
        if masked:args=args+(attention_mask,)
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(fn,*args,use_reentrant=False,preserve_rng_state=False)
        return fn(*args)
    for layer in writer.language_model.layers:
        layer.forward=types.MethodType(forward,layer)

def enable_rope_cache(writer):
    original=writer.get_rope_index
    cache={}
    def cached(input_ids,video_grid_thw=None,image_grid_thw=None,attention_mask=None,mm_token_type_ids=None,**kw):
        if image_grid_thw is not None or mm_token_type_ids is None or video_grid_thw is None:
            return original(input_ids=input_ids,video_grid_thw=video_grid_thw,image_grid_thw=image_grid_thw,attention_mask=attention_mask,mm_token_type_ids=mm_token_type_ids,**kw)
        b=input_ids.shape[0]
        # One video per chunk. Position is determined by the modality layout and grid, not token values.
        layout=torch.cat((mm_token_type_ids,attention_mask,video_grid_thw),dim=-1)
        positions=[]; deltas=[]
        for i,line in enumerate(layout.cpu().tolist()):
            key=tuple(line)
            if key not in cache:
                cache[key]=original(input_ids=input_ids[i:i+1],video_grid_thw=video_grid_thw[i:i+1],attention_mask=attention_mask[i:i+1],mm_token_type_ids=mm_token_type_ids[i:i+1],**kw)
            pos,delta=cache[key]
            positions.append(pos);deltas.append(delta)
        return torch.cat(positions,dim=1),torch.cat(deltas,dim=0)
    writer.get_rope_index=cached

def vblock(x,cos,sin,n,an,bn,aq,bq,ao,bo,cn,dn,au,bu,av,bv):
    z=F.layer_norm(x,(1024,),an,bn,1e-6)
    q,k,v=F.linear(z,aq,bq).reshape(-1,3,16,64).unbind(1)
    def rot(z):
        y=z.float()
        l,r=y.chunk(2,dim=-1)
        return (y*cos.float().unsqueeze(1)+torch.cat((-r,l),-1)*sin.float().unsqueeze(1)).to(z.dtype)
    q,k=rot(q),rot(k)
    q,k,v=[t.reshape(-1,n,16,64).transpose(1,2) for t in (q,k,v)]
    z=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(-1,1024)
    x=x+F.linear(z,ao,bo)
    z=F.layer_norm(x,(1024,),cn,dn,1e-6)
    return x+F.linear(F.gelu(F.linear(z,au,bu),approximate='tanh'),av,bv)
def replace_vis(writer):
    fn=torch.compile(vblock,fullgraph=True,dynamic=True)
    def forward(self,hidden_states,cu_seqlens,position_embeddings,**kw):
        a,m=self.attn,self.mlp
        n=hidden_states.shape[0]//(len(cu_seqlens)-1)
        return fn(hidden_states,*position_embeddings,n,self.norm1.weight,self.norm1.bias,
                a.qkv.weight,a.qkv.bias,a.proj.weight,a.proj.bias,self.norm2.weight,self.norm2.bias,
                m.linear_fc1.weight,m.linear_fc1.bias,m.linear_fc2.weight,m.linear_fc2.bias)
    for layer in writer.visual.blocks:
        layer.forward=types.MethodType(forward,layer)

def masked_block(x,cos,sin,wn,wq,wk,wv,wqn,wkn,wo,wp,wg,wu,wd,mask):

    b,t,d=x.shape
    z=norm(x,wn).bfloat16()
    cos=cos.unsqueeze(2)
    sin=sin.unsqueeze(2)
    q=rotate(F.linear(z,wq).view(b,t,16,128),wqn,cos,sin)
    k=rotate(F.linear(z,wk).view(b,t,8,128),wkn,cos,sin)
    v=F.linear(z,wv).view(b,t,8,128)
    if mask is not None:
        key=k.transpose(1,2).repeat_interleave(2,dim=1)
        value=v.transpose(1,2).repeat_interleave(2,dim=1)
        h=F.scaled_dot_product_attention(q.transpose(1,2),key,value,attn_mask=mask)
    else:
        h=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),is_causal=True,enable_gqa=True)
    x=x+F.linear(h.transpose(1,2).reshape(b,t,d),wo)
    z=norm(x,wp).bfloat16()
    return x+F.linear(F.silu(F.linear(z,wg))*F.linear(z,wu),wd)
