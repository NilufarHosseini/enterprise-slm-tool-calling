"""Reuse F first-pass predictions; one schema-error retry; no ground-truth feedback."""
from common import *
from slm_demo.core import parse_output,validate
from slm_demo.model import load_model,predict
from slm_demo.compare import compare


def validation_error(raw,tools):
    try: validate(parse_output(raw),tools)
    except (ValueError,TypeError) as e: return str(e)
    return None


def retry_messages(row,error):
    messages=make_messages(row)
    messages[0]['content'] += ('\nPrevious generation failed JSON/schema validation: '+error[:160]+'. '
        'Re-evaluate the original request. Output exactly one JSON object with only allowed fields. '
        'Do not invent values or tool capabilities. For independent supported calls use one calls array.')
    return messages


def guarded_item(row,first,generate):
    error=validation_error(first['raw_output'],row['tools'])
    if error is None:
        return {**first,'first_pass_raw_output':first['raw_output'],'retry_count':0,'first_pass_latency_s':first['latency_s'],'guardrail_status':'accepted_first'}
    # No expected answer is passed to the generator. Retry only schema-invalid responses.
    raw,perf=generate(retry_messages(row,error))
    item={**score(row,raw),**perf}
    for key in ('prompt_tokens','output_tokens'):
        if key in first and key in perf: item[key]=first[key]+perf[key]
    item.update({'first_pass_raw_output':first['raw_output'],'first_pass_error':error,'first_pass_exact_match':first['exact_match'],
                 'retry_count':1,'first_pass_latency_s':first['latency_s'],'retry_latency_s':perf['latency_s'],
                 'latency_s':first['latency_s']+perf['latency_s'],
                 'guardrail_status':'accepted_retry' if item['schema_valid'] else 'blocked_invalid'})
    return item


def main():
    require_root(); p=argparse.ArgumentParser(); backend_args(p); a=p.parse_args()
    adapter=OUT/'F-training/adapter'; loaded=None
    def generate(messages):
        nonlocal loaded
        if loaded is None: loaded=load_model(a.model_dir,a.max_length,a.backend,adapter=str(adapter))
        return predict(loaded[0],loaded[1],messages,a.max_length,a.max_new_tokens)
    for split in ('test','unseen'):
        base=check_baseline(a,split); source=OUT/f'F-lora-{split}'; compare(base,source)
        fs=read_summary(source)
        if Path(fs['metadata']['adapter']).resolve()!=adapter.resolve(): raise SystemExit('F adapter mismatch.')
        rows=read_jsonl(DATA/f'{split}.jsonl'); first=read_jsonl(source/'predictions.jsonl')
        if [r['id'] for r in rows]!=[r['id'] for r in first]: raise SystemExit('Row mismatch')
        out=OUT/f'G-guardrails-{split}'; out.mkdir(parents=True,exist_ok=False)
        results=[]
        with (out/'predictions.jsonl').open('x',encoding='utf-8') as f:
            for i,(r,pred) in enumerate(zip(rows,first),1):
                item=guarded_item(r,pred,generate); results.append(item)
                f.write(json.dumps(item,ensure_ascii=False)+'\n'); f.flush()
                if i%10==0 or i==len(rows): print(f'{split} {i}/{len(rows)}',flush=True)
        metrics=summarize(results)
        metrics.update({'retry_count':sum(r['retry_count'] for r in results),'blocked_invalid':sum(r['guardrail_status']=='blocked_invalid' for r in results),
                        'retry_recovered_exact_match':sum(r['retry_count'] and r['exact_match'] for r in results)})
        write_json(out/'summary.json',{'metadata':{**fs['metadata'],'guardrails':'one schema-error retry; reuse F first pass','first_pass_source':str(source)},'metrics':metrics})
        comparison=compare(source,out); comparison['interpretation']='Incremental guardrail effect, not additional fine-tuning.'
        write_json(OUT/f'F-vs-G-{split}.json',comparison); print(json.dumps(metrics,indent=2))
if __name__=='__main__': main()
