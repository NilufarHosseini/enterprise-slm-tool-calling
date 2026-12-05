"""Paired native REST API thinking ON vs OFF; no training or real tools."""
import argparse,time
import httpx
from common import *

BASE='http://127.0.0.1:1234/api/v1'

def native_generate(client, model_key, mode, messages):
    if len(messages)!=2: raise ValueError('Native C expects zero-shot system + user.')
    start=time.perf_counter()
    response=client.post(BASE+'/chat',json={'model':model_key,'system_prompt':messages[0]['content'],'input':messages[1]['content'],
        'temperature':0,'max_output_tokens':1024,'reasoning':mode,'stream':False,'store':False,'integrations':[]})
    response.raise_for_status(); data=response.json()
    output=data.get('output',[]); stats=data.get('stats',{})
    raw='\n'.join(x['content'] for x in output if x.get('type')=='message')
    return raw,{'latency_s':time.perf_counter()-start,'finish_reason':None,'native_stats':stats,
        'reasoning_item_present':any(x.get('type')=='reasoning' and bool(x.get('content')) for x in output),
        'model_instance_id':data.get('model_instance_id'),
        'tokens':{'prompt_tokens':stats.get('input_tokens'),'completion_tokens':stats.get('total_output_tokens'),'reasoning_tokens':stats.get('reasoning_output_tokens')}}

def main():
    require_root(); p=argparse.ArgumentParser(); p.add_argument('--ui-off',action='store_true',help='Use only after disabling thinking in LM Studio UI.'); a=p.parse_args()
    rows=balanced_samples()
    if a.ui_off:
        out=new_dir('C-ui-off'); summary=run_lm(out,rows,openai_generate,metadata={'runtime':'LM Studio OpenAI','thinking_requested':'off via UI'})
        pred=read_jsonl(out/'predictions.jsonl'); verified=all(r['tokens']['reasoning_tokens']==0 for r in pred)
        summary['metadata']['thinking_off_verified']=verified; write_json(out/'summary.json',summary)
        print('Thinking OFF verified by token counts:',verified); return
    with httpx.Client(timeout=120,trust_env=False) as client:
        resp=client.get(BASE+'/models'); resp.raise_for_status()
        found=[m for m in resp.json()['models'] if any(i['id']==MODEL_ID for i in m.get('loaded_instances',[]))]
        if len(found)!=1: raise SystemExit('Load qwen-local first; model not uniquely identified by native API.')
        m=found[0]; options=(m.get('capabilities',{}).get('reasoning') or {}).get('allowed_options',[])
        if not {'on','off'}.issubset(options): raise SystemExit(f'Native reasoning toggle unavailable ({options}). Try UI OFF and --ui-off, or skip C.')
        summaries={}
        for mode in ('on','off'):
            out=new_dir('C-native-'+mode)
            s=run_lm(out,rows,lambda messages:native_generate(client,MODEL_ID,mode,messages),metadata={'runtime':'LM Studio native REST','thinking_requested':mode,'model_key':m['key']})
            pred=read_jsonl(out/'predictions.jsonl')
            if mode=='off':
                s['metadata']['thinking_off_verified']=all(r['tokens']['reasoning_tokens']==0 and not r['reasoning_item_present'] for r in pred)
                write_json(out/'summary.json',s)
            summaries[mode]={'path':str(out),**s}
        comparison=new_dir('C-comparison'); write_json(comparison/'comparison.json',summaries)
        print('OFF verified:',summaries['off']['metadata']['thinking_off_verified']); print('Paired comparison:',comparison)
if __name__=='__main__': main()
