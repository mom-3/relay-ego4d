"""Fixed layout only: one model instance per constant grid and prompt, no KV cache."""
import torch
from transformers.models.qwen3_vl import modeling_qwen3_vl as vl
def prepare(model,batch):
    grid=batch['image_grid_thw']
    batch['position_ids']=model.get_rope_index(batch['input_ids'],image_grid_thw=grid,
        attention_mask=batch.get('attention_mask'),mm_token_type_ids=batch['mm_token_type_ids'])[0]
    v=model.visual
    idx,weights=vl.get_vision_interpolation_indices_and_weights(grid,num_grid_per_side=v.num_grid_per_side,
        mode=v.interpolation_mode,align_corners=v.interpolation_align_corners,spatial_merge_size=v.config.spatial_merge_size,kwargs={})
    ids=vl.get_vision_position_ids(grid,v.spatial_merge_size,kwargs={})
    cu,length=vl.get_vision_attention_seqlens(grid,v.config,kwargs={})
    pos=(v.pos_embed(idx)*weights[:,:,None]).sum(1).to(v.dtype)
    rope=v.rotary_emb(pos,ids)
    def fixed(hidden_states,grid_thw,**kwargs):
        assert grid_thw.data_ptr()==grid.data_ptr()
        h=v.patch_embed(hidden_states)+pos
        deep=[]
        for i,blk in enumerate(v.blocks):
            h=blk(h,cu_seqlens=cu,max_seqlen=length,position_embeddings=rope)
            if i in v.deepstack_visual_indexes:
                deep.append(v.deepstack_merger_list[v.deepstack_visual_indexes.index(i)](h))
        return vl.BaseModelOutputWithDeepstackFeatures(last_hidden_state=h,pooler_output=v.merger(h),deepstack_features=deep)
    v.forward=fixed
