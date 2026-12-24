from quest import *
import random,gc
from time import perf_counter as clock
def encode(t,s):return torch.tensor([t.encode(s,add_special_tokens=False)],device='cuda')
def generate(t,d,s,mode,n=32,fixed=False,page=16):
 torch.cuda.synchronize()
 torch.cuda.reset_peak_memory_stats()
 begin=clock()
 x=encode(t,s)
 logits,cache=d.prefill(x,mode,page)
 tok=logits.argmax()
 ids=[tok.item()]
 first=clock()
 stop={151643,151645}
 marks=[first]
 while len(ids)<n and (fixed or ids[-1] not in stop):
  logits=d.step(tok,cache)
  tok=logits.argmax()
  ids.append(tok.item())
  marks.append(clock())
 last=marks[-1]
 return dict(mode=mode,page=page,length=x.size(1),prediction=t.decode(ids,skip_special_tokens=True),tokens=ids,finish='stop' if ids[-1] in stop else 'limit',ttft_ms=(first-begin)*1000,tpot_ms=1000*(last-first)/(len(ids)-1) if len(ids)>1 else None,wall_s=last-begin,peak_mib=torch.cuda.max_memory_allocated()/2**20,marks_ms=[(i-begin)*1000 for i in marks])
def nll(t,d,r,mode):
 tokens=encode(t,r['context'])
 # Hold out a natural continuation. Each measured target is predicted by a single-token decode.
 prefix=tokens[:,:-17]
 _,cache=d.prefill(prefix,mode)
 vals=[]
 for i in range(-17,-1):
  logits=d.step(tokens[0,i],cache)
  lp=logits.float().log_softmax(-1)
  vals.append(-lp[tokens[0,i+1]].item())
 return dict(id=r['_id'],task=r['dataset'],mode=mode,prefix=prefix.size(1),tokens=tokens[0,-17:].tolist(),loss=vals)
def profile(t,d,s,mode,page):
 x=encode(t,s)
 logits,cache=d.prefill(x,mode,page,True)
 tok=logits.argmax()
 result=[]
 for j in range(5):
  d.timings=defaultdict(list)
  st=event()
  z=d.step(tok,cache)
  end=event();end.synchronize()
  tok=z.argmax()
  row={k:sum(a.elapsed_time(b) for a,b in pairs) for k,pairs in d.timings.items()}
  if mode=='dense':row.update(select=0.,extrema=0.,gather=0.)
  elif mode.startswith('recent'):row['extrema']=0.
  row['full']=st.elapsed_time(end)
  row['build']=d.build_ms
  row['kept']=list(d.kept) if mode!='dense' else None
  d.timings=None
  if j:result.append(row)
 return dict(length=x.size(1),mode=mode,page=page,steps=result)
@torch.inference_mode()
def run():
 start()
 begin=clock()
 t,m=model(NAME)
 d=Decoder(m)
 print('model loaded',d.layout)
 selection=load(P/'selection.json')
 batch=[]
 for k,meta in selection.items():
  rows={x['_id']:x for x in records(k)}
  batch.extend(rows[i] for i in meta['ids'])
 assert len(batch)==40
 demo=prompt(t,batch[0])
 cold=generate(t,d,demo,'dense',n=2,fixed=True)
 cold['startup_s']=clock()-begin
 dump(P/'cold.json',cold)
 validate(d,encode(t,demo))
 with (P/'warmup.jsonl').open('w',encoding='utf8') as f:
  for mode in MODES:put(f,generate(t,d,demo,mode,3,True))
 rng=random.Random(42)
 with (P/'predictions.jsonl').open('w',encoding='utf8') as f:
  for j,r in enumerate(batch):
   s=prompt(t,r)
   for mode in rng.sample(MODES,len(MODES)):
    res=generate(t,d,s,mode)
    assert res['length']==selection[r['dataset']]['lengths'][r['_id']]
    put(f,dict(id=r['_id'],task=r['dataset'],**res))
   print('quality',j+1,time.strftime('%T'),round(clock()-begin,1),res['peak_mib'])
 with (P/'nll.jsonl').open('w',encoding='utf8') as f:
  for r in batch[:4]+batch[20:24]:
   for mode in MODES:put(f,nll(t,d,r,mode))
   print('nll',r['_id'],round(clock()-begin,1))
 # Raw text prefixes are used for the fixed-length microbenchmark only.
 long=max(records('qasper'),key=lambda x:len(x['context']))
 tokens=t.encode(long['context'],add_special_tokens=False)
 with (P/'performance.jsonl').open('w',encoding='utf8') as perf,(P/'profile.jsonl').open('w',encoding='utf8') as prof:
  for n in [2048,4096,8192]:
   s=t.decode(tokens[:n])
   print('timing',n,time.strftime('%T'))
   for rep in range(2):
    for mode in rng.sample(MODES,len(MODES)):
     res=generate(t,d,s,mode,12,True)
     put(perf,dict(id=long['_id'],rep=rep,**res))
   for mode in MODES:
    put(prof,profile(t,d,s,mode,16))
   put(prof,profile(t,d,s,'cached25',32))
   print('done',n,round(clock()-begin,1),time.strftime('%T'))
if __name__=='__main__':run()
