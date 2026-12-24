from stage2_common import *
import zipfile,random
P=Path(__file__).resolve().parent
NAME='Qwen2.5-1.5B-Instruct'
def records(task):
 z=zipfile.ZipFile(P/'raw/data.zip')
 return [json.loads(x) for x in z.open('data/'+task+'.jsonl')]
def prompt(t,r):
 text=load(P/'raw/dataset2prompt.json')[r['dataset']].format(**r)
 return t.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True)
def freeze():
 from transformers import AutoTokenizer
 t=AutoTokenizer.from_pretrained(MODELS/NAME,local_files_only=True)
 sel={}
 for task in ['qasper','multifieldqa_zh']:
  rows=records(task)
  lens={r['_id']:len(t.encode(prompt(t,r),add_special_tokens=False)) for r in rows}
  print(task,len(lens),np.percentile(list(lens.values()),[0,10,25,50,100]))
  for hi in (3500,4096,4608,5120,6144,7168,8192):
   ids=[k for k,v in lens.items() if 1500<=v<=hi]
   if len(ids)>=20:break
  print(hi,len(ids))
  random.Random(20261222).shuffle(ids)
  sel[task]=dict(total=len(rows),eligible=len(ids),eligible_rate=len(ids)/len(rows),selected_rate=len(ids[:20])/len(rows),bounds=[1500,hi],ids=ids[:20],lengths=lens)
 dump(P/'selection.json',sel)
if __name__=='__main__':freeze()
