"""Paired comparison; reject incompatible runs rather than publish misleading gains."""
import argparse,json,random
from pathlib import Path
from .dataset import read_jsonl

MATCH_KEYS=('prompt_sha256','model_files','backend','dtype','split','dataset_sha256','row_ids','max_length','max_new_tokens','do_sample','torch','transformers')
def compare(base,tuned):
    a,b=[json.loads((Path(p)/'summary.json').read_text(encoding='utf-8')) for p in (base,tuned)]
    diffs=[k for k in MATCH_KEYS if a['metadata'].get(k)!=b['metadata'].get(k)]
    if diffs: raise ValueError('Incompatible evaluations: '+', '.join(diffs))
    aa,bb=[read_jsonl(Path(p)/'predictions.jsonl') for p in (base,tuned)]
    if [r['id'] for r in aa]!=a['metadata']['row_ids'] or [r['id'] for r in bb]!=b['metadata']['row_ids']: raise ValueError('Incomplete/mismatched prediction files')
    delta=[int(y['exact_match'])-int(x['exact_match']) for x,y in zip(aa,bb)]
    if not delta: raise ValueError('No paired results')
    rng=random.Random(42); boot=sorted(sum(rng.choices(delta,k=len(delta)))/len(delta) for _ in range(2000))
    metrics={k:{'baseline':v,'finetuned':b['metrics'][k],'delta_pp':100*(b['metrics'][k]-v)} for k,v in a['metrics'].items() if type(v) is float and k not in ('mean_latency_s',) and isinstance(b['metrics'].get(k),(float,int))}
    return {'metrics':metrics,'paired_exact_match':{'n':len(delta),'improved':delta.count(1),'regressed':delta.count(-1),'unchanged':delta.count(0),'delta_pp':100*sum(delta)/len(delta),'bootstrap_95_ci_pp':[100*boot[50],100*boot[1949]]},'warning':'Different few-shot settings: this measures combined changes, not isolated LoRA.' if a['metadata']['few_shot_ids']!=b['metadata']['few_shot_ids'] else None}

def main():
    p=argparse.ArgumentParser(); p.add_argument('baseline'); p.add_argument('finetuned'); p.add_argument('--out',default='outputs/comparison.json'); a=p.parse_args(); result=compare(a.baseline,a.finetuned); path=Path(a.out); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
