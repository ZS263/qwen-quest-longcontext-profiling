from sample import *
import re,string,ast,jieba
from collections import Counter
# Only the corresponding pure QA functions from the pinned LongBench files.
def reference():
 env=dict(re=re,string=string,jieba=jieba,Counter=Counter)
 for filename,sha,names in [('metrics.py','e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323',['normalize_answer','normalize_zh_answer','f1_score','qa_f1_score','qa_f1_zh_score']),('eval.py','1a3acfc25d9b053e9bb75c479f7e385d0cb9989f0f7115346b7d632655967721',['scorer'])]:
  data=(P/'raw'/filename).read_bytes()
  assert hashlib.sha256(data).hexdigest()==sha
  module=ast.parse(data)
  module.body=[x for x in module.body if isinstance(x,ast.FunctionDef) and x.name in names]
  exec(compile(module,filename,'exec'),env)
 env['dataset2metric']={'qasper':env['qa_f1_score'],'multifieldqa_zh':env['qa_f1_zh_score']}
 return env['scorer']
def speed(rows):
 tt=[];tp=[];duration=0;total=0
 for r in rows:
  stamps=r['marks_ms']
  tt.append(stamps[0]);duration+=stamps[-1]/1000
  assert len(stamps)==len(r['tokens'])
  total+=len(stamps)
  if len(stamps)>1:tp.append((stamps[-1]-stamps[0])/(len(stamps)-1))
 return dict(n=len(rows),ttft=pct(tt),tpot=pct(tp) if tp else None,single=len(tt)-len(tp),tokens_s=total/duration,tokens=total,wall_s=duration,peak_mib=max(r['peak_mib'] for r in rows))
def report():
 score=reference()
 sel=load(P/'selection.json')
 raw={r['_id']:r for k in sel for r in records(k)}
 ids={i for task in sel.values() for i in task['ids']}
 align=load(P/'alignment.json')
 assert len(align)==8 and all(x['argmax_equal'] and max(x['logits'],x['keys'],x['values'])<.01 for x in align)
 out=dict(model=NAME,layout=[28,12,2,128],selection={k:{**{a:b for a,b in d.items() if a!='lengths'},'minmax':[min(d['lengths'][i] for i in d['ids']),max(d['lengths'][i] for i in d['ids'])]} for k,d in sel.items()},alignment_max={k:max(x[k] for x in align) for k in ('logits','keys','values')},cold=load(P/'cold.json'),methods={},profile={})
 pred=list(lines(P/'predictions.jsonl'))
 perf=list(lines(P/'performance.jsonl'))
 losses=list(lines(P/'nll.jsonl'))
 modes=['dense','recent25','recompute25','cached25','recent50','recompute50','cached50']
 assert len(pred)==280 and len(perf)==42 and len(losses)==56
 md=['# I1 · Qwen2.5-1.5B-Instruct / Quest 解码','',f"FP16，28 层，12 Q / 2 KV，头维 128。全选跨页对齐最大绝对误差 {out['alignment_max']}。稠密 prefill 按 1536 token 分块，保留全量 DynamicCache。Quest 只缩减解码时参与注意力的 KV，不能按保留比例宣称显存节省。每个 KV 头取对应 6 个查询头上界最大值排序，页长 16，预算向上取整且含首尾页。",'']
 for k,d in out['selection'].items():
  md.append(f"{k} 的 {d['total']} 条中 {d['eligible']} 条符合 1500–3500 token，入围 {d['eligible_rate']:.1%}。种子 20261222 选 {len(d['ids'])} 条，实际范围 {d['minmax']}，完整问答提示无截断。")
 md+=['','## 质量与独立定长性能','', '方法 | Qasper F1 | 中文 F1 | NLL | PPL | TTFT 中位 ms | TPOT 中位 ms | tok/s | 峰值 MiB','---|---:|---:|---:|---:|---:|---:|---:|---:']
 tokens={}
 for m in modes:
  a=[r for r in pred if r['mode']==m]
  b=[r for r in perf if r['mode']==m]
  l=[r for r in losses if r['mode']==m]
  assert len(a)==40 and {r['id'] for r in a}==ids and len(b)==6 and len(l)==8
  for r in l:
   assert len(r['loss'])==16 and tokens.setdefault(r['id'],r['tokens'])==r['tokens']
  nll=statistics.mean(v for r in l for v in r['loss'])
  f1={}
  for k,d in sel.items():
   rs=[r for r in a if r['task']==k]
   assert len(rs)==20 and all(r['length']==d['lengths'][r['id']] for r in rs)
   f1[k]=score(k,[r['prediction'] for r in rs],[raw[r['id']]['answers'] for r in rs],None)
  assert all(len(r['tokens'])==12 for r in b)
  sp=speed(b)
  by_length={str(n):speed([r for r in b if r['length']==n]) for n in sorted(set(r['length'] for r in b))}
  out['methods'][m]=dict(f1=f1,nll=nll,ppl=math.exp(nll),nll_tokens=sum(len(r['loss']) for r in l),quality_timing=speed(a),fixed=sp,by_length=by_length,limit=sum(r['finish']=='limit' for r in a),failed=40-len(a))
  md.append(' | '.join([m,*[f'{v:.3f}' for v in [*f1.values(),nll,math.exp(nll),sp['ttft']['p50'],sp['tpot']['p50'],sp['tokens_s'],sp['peak_mib']]]]))
 md+=['','质量按官方数据模板外包 Qwen chat，贪心最多 32 token，允许 EOS，使用官方 eval.py 的 scorer 与 metrics.py 两个 QA F1，0–100 分。不能对比全榜。NLL 使用每任务所选前 4 个 context 的末 16 个 token，逐步输入前一真实 token 走解码，合并共 128 个目标。','','性能使用独立真实文本前缀 2K / 4K / 8K，每长度各 2 次，每次强制 12 token。冷启动和各模式一次预热另存。墙钟从本地收到文本到首 token ID 回传，含分词，TPOT 取首末间隔除以 11，吞吐含 prefill。小样本分位仅供诊断。','','## CUDA 事件单步分解（ms）','','长度 | 策略 | 页长 | 建表一次 | KV 更新 | 极值 | 选页 | gather | SDPA | 全模型','---|---|---:|---:|---:|---:|---:|---:|---:|---:']
 for r in lines(P/'profile.jsonl'):
  key=f"{r['length']}_{r['mode']}_{r['page']}"
  vals={k:statistics.mean(v[k] for v in r['steps']) for k in ['build','kv_update','extrema','select','gather','attention','full']}
  out['profile'][key]=vals
  md.append(' | '.join([str(r['length']),r['mode'],str(r['page']),*[f'{v:.3f}' for v in vals.values()]]))
 assert len(out['profile'])==24
 md+=['','各层事件求和，丢弃首步再平均 4 步。事件与 Python 调度会引入开销，投影、MLP 等包含在全模型内。墙钟净收益单独按下表判断。','','长度 | dense TPOT | cached25 TPOT | cached50 TPOT | 25% 加速比 | 50% 加速比','---|---:|---:|---:|---:|---:']
 for n in out['methods']['dense']['by_length']:
  vals=[out['methods'][k]['by_length'][n]['tpot']['p50'] for k in ['dense','cached25','cached50']]
  md.append(' | '.join([n,*[f'{v:.3f}' for v in vals+[vals[0]/vals[1],vals[0]/vals[2]]]]))
 pairs={}
 for suffix in ['25','50']:
  aa,bb=[{x['id']:x['tokens'] for x in pred if x['mode']==m+suffix} for m in ('cached','recompute')]
  la,lb=[{x['id']:x['loss'] for x in losses if x['mode']==m+suffix} for m in ('cached','recompute')]
  pairs[suffix]=dict(equal_predictions=sum(aa[i]==bb[i] for i in aa),max_loss_diff=max(abs(v-w) for i in la for v,w in zip(la[i],lb[i])))
 out['equivalence']=pairs
 md+=['','同一保留率下重算与缓存的逐条一致性为 '+str(pairs)+'。']
 for rate in ['25','50']:
  cached=out['methods']['cached'+rate]['by_length']
  faster=[k for k,v in cached.items() if v['tpot']['p50']<out['methods']['dense']['by_length'][k]['tpot']['p50']]
  md+=['',f"缓存 {rate}% 的 TPOT 低于稠密基线的实测长度为 "+('、'.join(faster) if faster else '无，未观测到净加速拐点')+'。']
 md+=['','加速比须超过 1 才有实测收益。仅覆盖以上长度和本机 PyTorch 路径，不能据此外推更长输入、融合内核或昇腾。根目录运行 .\\stage2.ps1 I1，独立复算用 Verify。']
 save_md(P/'SUMMARY.md','\n'.join(md))
 dump(P/'metrics.json',out)
 print('\n'.join(md))
if __name__=='__main__':report()
