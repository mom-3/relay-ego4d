import torch
from stream import pixels
def clos(f):return dict(zip(f.__code__.co_freevars,[x.cell_contents for x in f.__closure__]))
def make_route(model,batch,idx,trim):
    visual,lm=model.visual,model.language_model
    grid=batch['image_grid_thw']
    layout=batch['input_ids']
    batchsize=layout.shape[0]
    length=int(idx[-1])+1 if trim else layout.shape[1]
    assert batch['attention_mask'].all() and torch.equal((layout==model.config.image_token_id).sum(-1),torch.full((batchsize,),len(idx),device=idx.device))
    xbase=lm.embed_tokens(layout[:,:length]).contiguous()
    p=batch['position_ids'][:,:,:length].contiguous()
    rope=lm.rotary_emb(xbase,p[-3:])
    def forward(x):
        image=visual.forward(x.to(visual.dtype),grid_thw=grid)
        h=xbase.clone()
        h.index_copy_(1,idx,image.pooler_output.view(batchsize,-1,2048))
        for i,layer in enumerate(lm.layers):
            h=layer(h,position_embeddings=rope,attention_mask=None,use_cache=False)
            if i<len(image.deepstack_features):
                vals=image.deepstack_features[i].view(batchsize,-1,2048)
                h.index_copy_(1,idx,h.index_select(1,idx)+vals)
        return h
    return forward
def pair(enc,trim):
    d=clos(enc.__wrapped__)
    w,r=clos(d['write']),clos(d['read'])
    wr=make_route(w['writer'],w['w'],w['wm'],trim)
    rd=make_route(r['reader'].model,r['r'],r['rm'],trim)
    def f(rgb):
        pix=pixels(rgb)
        z=w['writer'].language_model.norm(wr(pix)).index_select(1,w['wm']).view(64,8,112,2048)
        k=z.mean(2)
        q=rd(pix).index_select(1,r['rm']).mean(1).view(64,8,2048)
        r['bucket'].clear()
        return z,k,q
    return f
def capture(f,rgb):
    static=rgb.cuda()
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        tmp=f(static)
    torch.cuda.current_stream().wait_stream(side)
    del tmp
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=side):
        outputs=f(static)
    def replay(batch):
        n=len(batch)//8
        static[:len(batch)].copy_(batch,non_blocking=True)
        graph.replay()
        return tuple(x[:n].clone() for x in outputs)
    return replay
