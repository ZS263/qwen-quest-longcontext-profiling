"""Batch-one Qwen2.5 decode. Dense prefill, RoPE before cache, per-KV-head paging."""
from sample import *
import torch,types
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from collections import defaultdict
from time import perf_counter as clock
MODES=['dense','recent25','recompute25','cached25','recent50','recompute50','cached50']
def event():
 e=torch.cuda.Event(enable_timing=True)
 e.record()
 return e
class Decoder:
 def __init__(self,m):
  self.m=m
  c=m.config
  self.layout=[c.num_hidden_layers,c.num_attention_heads,c.num_key_value_heads,c.hidden_size//c.num_attention_heads]
  assert self.layout==[28,12,2,128] and c._attn_implementation=='sdpa' and m.dtype==torch.float16
  self.orig=[l.self_attn.forward for l in m.model.layers]
  self.timings=None
 def install(self,custom):
  for l,fn in zip(self.m.model.layers,self.orig):
   l.self_attn.forward=types.MethodType(self.new_forward(),l.self_attn) if custom else fn
 def new_forward(self):
  dec=self
  def forward(layer,hidden_states,position_embeddings,attention_mask,past_key_values,cache_position,**kw):
   assert hidden_states.shape[:2]==(1,1) and attention_mask is None
   project=lambda f:f(hidden_states).view(1,1,-1,layer.head_dim).transpose(1,2)
   q,k,v=map(project,(layer.q_proj,layer.k_proj,layer.v_proj))
   cos,sin=position_embeddings
   q,k=apply_rotary_pos_emb(q,k,cos,sin)
   i=layer.layer_idx
   ev=dec.timings
   if ev is not None:t=event()
   k,v=past_key_values.update(k,v,i,{'sin':sin,'cos':cos,'cache_position':cache_position})
   if ev is not None:
    n=event();ev['kv_update'].append((t,n));t=n
   if dec.kind in ('cached','recompute'):
    lo,hi=dec.bounds(k,i)
   if ev is not None:
    n=event();ev['extrema'].append((t,n));t=n
   if dec.kind!='dense':
    pages=(k.size(2)+dec.page-1)//dec.page
    keep=min(pages,max(2,math.ceil(pages*dec.ratio)))
    if dec.kind=='recent':
     selected=torch.arange(pages-keep,pages,device='cuda')
     selected[0]=0
     selected=selected.expand(2,-1)
    else:
     # Per-query Quest upper bound. Six query heads share a KV head.
     qq=q.reshape(2,6,1,128)
     score=torch.maximum(qq*lo[:,None],qq*hi[:,None]).sum(-1,dtype=torch.float32).amax(1)
     score[:,0]=float('inf')
     score[:,-1]=float('inf')
     selected=score.topk(keep,dim=1,sorted=False).indices.sort(dim=1).values
    dec.kept=(keep,pages)
   if ev is not None:
    n=event();ev['select'].append((t,n));t=n
   if dec.kind!='dense':
    ids=(selected[:,:,None]*dec.page+dec.offsets).flatten(1)
    valid=(keep-1)*dec.page+((k.size(2)-1)%dec.page)+1
    ix=ids[None,:,:valid,None].expand(1,2,-1,128)
    k=torch.gather(k,2,ix)
    v=torch.gather(v,2,ix)
   if ev is not None:
    n=event();ev['gather'].append((t,n));t=n
   out,_=sdpa_attention_forward(layer,q,k,v,None,dropout=0.,scaling=layer.scaling)
   if ev is not None:ev['attention'].append((t,event()))
   return layer.o_proj(out.reshape(1,1,-1)),None
  return forward
 def bounds(self,k,i,build=False):
  x=k[0]
  n=x.size(1)
  p=self.page
  if build or self.kind=='recompute':
   full=n//p
   parts=x[:,:full*p].reshape(2,full,p,128)
   lo,hi=torch.aminmax(parts,dim=2)
   if n%p:
    a,b=torch.aminmax(x[:,full*p:],dim=1,keepdim=True)
    lo,hi=torch.cat((lo,a),1),torch.cat((hi,b),1)
  else:
   lo,hi=self.meta[i]
   if (n-1)%p==0:
    lo,hi=torch.cat((lo,x[:,-1:]),1),torch.cat((hi,x[:,-1:]),1)
   else:
    torch.minimum(lo[:,-1],x[:,-1],out=lo[:,-1])
    torch.maximum(hi[:,-1],x[:,-1],out=hi[:,-1])
  if self.kind=='cached':self.meta[i]=(lo,hi)
  return lo,hi
 def prefill(self,tokens,mode,page=16,profile=False):
  self.meta={}
  self.page=page
  self.kind=mode.rstrip('0123456789')
  self.ratio=int(mode[len(self.kind):] or 100)/100
  self.offsets=torch.arange(page,device='cuda')
  self.install(False)
  # Cap prefill temporaries on platforms without FlashAttention.
  cache=None
  for chunk in tokens.split(1536,dim=1):
   output=self.m(input_ids=chunk,use_cache=True,past_key_values=cache,logits_to_keep=1)
   cache=output.past_key_values
  if profile:t=event()
  if self.kind=='cached':
   for i,l in enumerate(cache.layers):self.bounds(l.keys,i,True)
  if profile:
   end=event();end.synchronize()
   self.build_ms=t.elapsed_time(end) if self.kind=='cached' else 0.
  self.install(mode!='dense' or profile)
  return output.logits[0,-1],cache
 def step(self,token,cache):
  return self.m(input_ids=token.reshape(1,1),past_key_values=cache,use_cache=True,logits_to_keep=1).logits[0,-1]
def validate(dec,tokens):
 rows=[]
 # Cross a page boundary on the first two incremental steps.
 x=tokens[:,:1535]
 gold,ref=dec.prefill(x,'dense')
 expected=[]
 for tok in tokens[0,1535:1539]:
  z=dec.step(tok,ref)
  expected.append(z)
 for mode in ('cached100','recompute100'):
  a,cache=dec.prefill(x,mode)
  for j,tok in enumerate(tokens[0,1535:1539]):
   z=dec.step(tok,cache)
   err=lambda a,b:float((a.float()-b.float()).abs().max())
   diffs=[(l.keys-r.keys[:,:,:1536+j]).abs().amax() for l,r in zip(cache.layers,ref.layers)]
   dv=[(l.values-r.values[:,:,:1536+j]).abs().amax() for l,r in zip(cache.layers,ref.layers)]
   rec=dict(mode=mode,step=j+1,logits=err(z,expected[j]),keys=float(torch.stack(diffs).amax()),values=float(torch.stack(dv).amax()),argmax_equal=bool(z.argmax()==expected[j].argmax()))
   if mode=='cached100':
    for i,l in enumerate(cache.layers):
     low,high=dec.meta[i]
     lo,hi=dec.bounds(l.keys,i,True)
     assert torch.equal(low,lo) and torch.equal(high,hi)
   rows.append(rec)
 dump(P/'alignment.json',rows)
 print('alignment',rows)
 assert all(max(x['logits'],x['keys'],x['values'])<0.01 and x['argmax_equal'] for x in rows)

