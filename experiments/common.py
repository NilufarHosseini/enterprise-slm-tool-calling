"""Shared helpers for the C-G extension. Run scripts from the project root."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime

from slm_demo.core import canonical, SYSTEM, TOOLS, DESCRIPTIONS, make_messages
from slm_demo.dataset import read_jsonl
from slm_demo.metrics import score, summarize

DATA = Path('data')
OUT = Path('outputs')
MODEL = Path.home() / 'foundry-local-demo/models/unsloth/Qwen3.5-2B'
MODEL_ID = 'qwen-local'
CATEGORIES = ('single', 'multi', 'clarify', 'abstain')


def require_root():
    if not (DATA/'manifest.json').is_file():
        raise SystemExit('Run from foundry-local-demo (project root).')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_summary(path):
    return json.loads((Path(path)/'summary.json').read_text(encoding='utf-8'))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def new_dir(prefix):
    path = OUT / (prefix + '-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    path.mkdir(parents=True, exist_ok=False)
    return path


def balanced_samples(n=3):
    rows = read_jsonl(DATA/'validation.jsonl')
    return [r for cat in CATEGORIES for r in [x for x in rows if x['category']==cat][:n]]


def few_shot_examples():
    train = read_jsonl(DATA/'train.jsonl')
    return [next(r for r in train if r['category']==cat) for cat in CATEGORIES]


def run_module(module, *args):
    subprocess.run([sys.executable, '-m', module, *map(str,args)], check=True)


def backend_args(p):
    p.add_argument('--backend', choices=['unsloth','peft'], default='unsloth')
    p.add_argument('--model-dir', default=str(MODEL))
    p.add_argument('--max-length', type=int, default=1024)
    p.add_argument('--max-new-tokens', type=int, default=192)


def evaluation_args(a, split, out):
    return ['--backend',a.backend,'--model-dir',a.model_dir,'--max-length',a.max_length,
            '--max-new-tokens',a.max_new_tokens,'--split',split,'--out',out]


def check_baseline(a, split='test'):
    path=OUT/f'E-base-{split}'
    s=read_summary(path)
    meta=s['metadata']
    checks={'backend':a.backend,'model_dir':str(Path(a.model_dir).resolve()),
            'max_length':a.max_length,'max_new_tokens':a.max_new_tokens,
            'dataset_sha256':sha(DATA/f'{split}.jsonl'),'adapter':None,'split':split,
            'few_shot_ids':[], 'dtype':'BF16','do_sample':False,
            'prompt_sha256':hashlib.sha256(canonical([SYSTEM,TOOLS,DESCRIPTIONS]).encode()).hexdigest()}
    diff=[k for k,v in checks.items() if meta.get(k)!=v]
    rows=read_jsonl(DATA/f'{split}.jsonl')
    predictions=read_jsonl(path/'predictions.jsonl')
    ids=[r['id'] for r in rows]
    if meta['row_ids']!=ids or [r['id'] for r in predictions]!=ids or s['metrics']['n']!=len(ids): diff.append('complete rows')
    if diff: raise SystemExit('Baseline mismatch: '+', '.join(diff))
    return path


def token_stats(items):
    def avg(vals): return sum(vals)/len(vals) if vals else None
    keys=('prompt_tokens','completion_tokens','reasoning_tokens')
    result={}
    for key in keys:
        vals=[r.get('tokens',{}).get(key) for r in items]
        nums=[v for v in vals if type(v) in (int,float)]
        result['mean_'+key]=avg(nums)
        result[key+'_observations']=len(nums)
    return result


def run_lm(out, rows, generate, examples=(), metadata=None):
    """Score only after generation; never send expected answers except training examples."""
    results=[]
    with (out/'predictions.jsonl').open('x',encoding='utf-8') as f:
        for i,row in enumerate(rows,1):
            raw,perf=generate(make_messages(row,examples))
            item={**score(row,raw),**perf}
            results.append(item)
            f.write(json.dumps(item,ensure_ascii=False)+'\n'); f.flush()
            print(f'{i}/{len(rows)} {row["id"]}: exact={item["exact_match"]}, {item["latency_s"]:.2f}s',flush=True)
    summary={'metadata':{'model':'Qwen3.5-2B-Q8_0','model_id':MODEL_ID,'split':'validation','training':'none','temperature':0,'max_tokens':1024,
                         'row_ids':[r['id'] for r in rows],'few_shot_ids':[r['id'] for r in examples],
                         'dataset_sha256':sha(DATA/'validation.jsonl'),'prompt_sha256':hashlib.sha256(canonical([SYSTEM,TOOLS,DESCRIPTIONS]).encode()).hexdigest(),
                         **(metadata or {})},'metrics':{**summarize(results),**token_stats(results)}}
    write_json(out/'summary.json',summary)
    print(json.dumps(summary['metrics'],indent=2)); print('Saved:',out)
    return summary


def openai_generate(messages):
    import time,httpx
    from openai import OpenAI
    start=time.perf_counter()
    with OpenAI(base_url='http://127.0.0.1:1234/v1',api_key='local',timeout=120,max_retries=0,http_client=httpx.Client(trust_env=False)) as client:
        res=client.chat.completions.create(model=MODEL_ID,messages=messages,temperature=0,max_tokens=1024)
    c=res.choices[0]; usage=res.usage.model_dump() if res.usage else {}
    details=usage.get('completion_tokens_details') or {}
    return c.message.content or '', {'latency_s':time.perf_counter()-start,'finish_reason':c.finish_reason,'usage':usage,
        'tokens':{'prompt_tokens':usage.get('prompt_tokens'),'completion_tokens':usage.get('completion_tokens'),'reasoning_tokens':details.get('reasoning_tokens')}}
