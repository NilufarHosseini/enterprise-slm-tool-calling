"""Run the same BF16 evaluation before and after tuning; save each raw prediction."""
import argparse,json,hashlib,time
from pathlib import Path
from .core import make_messages, SYSTEM, TOOLS, DESCRIPTIONS, canonical
from .dataset import read_jsonl,write_jsonl
from .metrics import score,summarize
from .model import DEFAULT_MODEL,load_model,predict

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model-dir',default=str(DEFAULT_MODEL)); p.add_argument('--adapter'); p.add_argument('--backend',choices=['unsloth','peft'],default='unsloth'); p.add_argument('--data',default='data'); p.add_argument('--split',choices=['validation','test','unseen'],default='test'); p.add_argument('--limit',type=int,default=0); p.add_argument('--out',required=True); p.add_argument('--max-length',type=int,default=1024); p.add_argument('--max-new-tokens',type=int,default=192); p.add_argument('--few-shot',action='store_true'); a=p.parse_args()
    root=Path(a.data); path=root/f'{a.split}.jsonl'; rows=read_jsonl(path)
    if a.limit: rows=rows[:a.limit]
    examples=[]
    if a.few_shot:
        train=read_jsonl(root/'train.jsonl')
        examples=[next(r for r in train if r['category']==cat) for cat in ('single','clarify','abstain')]
    model,tok,_=load_model(a.model_dir,a.max_length,a.backend,adapter=a.adapter)
    import torch, transformers
    torch.cuda.reset_peak_memory_stats()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists() or (out/'predictions.jsonl').exists(): raise SystemExit('Choose a new --out directory; refusing to overwrite evaluation results.')
    result=[]
    # Persist incrementally; a stopped run is inspectable but has no summary.
    with (out/'predictions.jsonl').open('w',encoding='utf-8') as f:
        for i,row in enumerate(rows,1):
            raw,perf=predict(model,tok,make_messages(row,examples),a.max_length,a.max_new_tokens)
            item={**score(row,raw),**perf}; result.append(item)
            f.write(json.dumps(item,ensure_ascii=False)+'\n'); f.flush()
            if i%10==0 or i==len(rows): print(f'{i}/{len(rows)} exact match: {sum(x["exact_match"] for x in result)/i:.1%}',flush=True)
    model_path=Path(a.model_dir).resolve()
    fingerprint={x.name:{'bytes':x.stat().st_size,**({'sha256':hashlib.sha256(x.read_bytes()).hexdigest()} if x.suffix in {'.json','.jinja'} else {})} for x in sorted(model_path.iterdir()) if x.is_file() and (x.suffix in {'.json','.jinja','.safetensors'})}
    summary={'metadata':{'model_dir':str(model_path),'model_files':fingerprint,'prompt_sha256':hashlib.sha256(canonical([SYSTEM,TOOLS,DESCRIPTIONS]).encode()).hexdigest(),'adapter':a.adapter,'backend':a.backend,'dtype':'BF16','split':a.split,'dataset_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'row_ids':[r['id'] for r in rows],'few_shot_ids':[e['id'] for e in examples],'max_length':a.max_length,'max_new_tokens':a.max_new_tokens,'do_sample':False,'torch':torch.__version__,'transformers':transformers.__version__,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30},'metrics':summarize(result)}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary['metrics'],indent=2))
if __name__=='__main__': main()
