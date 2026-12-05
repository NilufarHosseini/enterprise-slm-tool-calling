import json
from pathlib import Path
import pytest
from slm_demo.core import BASE_TOOLS, UNSEEN_TOOLS, call, clarify, abstain, canonical, parse_output, validate, execute, make_messages
from slm_demo.dataset import read_jsonl
from slm_demo.metrics import score, summarize
from slm_demo.model import training_example, check_model
from slm_demo.compare import compare

ROOT=Path(__file__).resolve().parents[1]

def sample(expected=None):
    return {'id':'1','category':'single','question':'Check stock','tools':BASE_TOOLS,'expected':expected or call('get_inventory',sku='SKU-1',warehouse='WH-1')}

def test_data_integrity():
    seen=set(); ids=set()
    for split,n in [('train',2400),('validation',300),('test',300),('unseen',120)]:
        rows=read_jsonl(ROOT/'data'/f'{split}.jsonl'); assert len(rows)==n
        for row in rows:
            assert row['question'].casefold() not in seen; seen.add(row['question'].casefold())
            assert row['id'] not in ids; ids.add(row['id']); assert row['split']==split
            validate(row['expected'],row['tools'])
            if split!='unseen': assert not set(row['tools'])&set(UNSEEN_TOOLS)
            else: assert set(UNSEEN_TOOLS)<=set(row['tools'])
            assert score(row,canonical(row['expected']))['task_success']

def test_wrong_argument_can_execute_but_not_succeed():
    row=sample(); wrong=call('get_inventory',sku='SKU-2',warehouse='WH-1'); m=score(row,canonical(wrong)); assert m['tool_correct'] and m['execution_success']; assert not m['arguments_correct'] and not m['task_success']

def test_multi_calls_order_independent():
    a=call('get_inventory',sku='X',warehouse='A'); b=call('get_pipeline_status',pipeline='p',environment='prod'); expected={'action':'call','calls':a['calls']+b['calls']}; reversed_obj={'action':'call','calls':list(reversed(expected['calls']))}; assert score(sample(expected),canonical(reversed_obj))['exact_match']

@pytest.mark.parametrize('bad',['```json\n{}\n```','{"action":"abstain","action":"call"}','{"x":NaN}','[]','not JSON'])
def test_strict_json(bad):
    with pytest.raises(ValueError): parse_output(bad)

@pytest.mark.parametrize('bad',[{'action':'call','calls':[]},{'action':'call','calls':[{'tool':'delete_data','arguments':{}}]},{'action':'call','calls':[{'tool':'get_inventory','arguments':{'sku':'X'}}]},call('get_sales_metrics',country='Germany',year=True,quarter=1,metric='revenue'),call('get_sales_metrics',country='Germany',year=2026,quarter=9,metric='revenue'),call('get_pipeline_status',pipeline='X',environment='production'),{'action':'clarify','tool':'get_inventory','missing':['unknown']},{'action':'abstain','extra':True},call('get_inventory',sku='X',warehouse=''),{'action':'clarify','tool':[],'missing':[]}, {'action':'call','calls':[{'tool':{},'arguments':{}}]}])
def test_invalid_actions_rejected(bad):
    with pytest.raises(ValueError): validate(bad,BASE_TOOLS)
    assert not score(sample(),canonical(bad))['task_success']

def test_abstention_and_clarification_denominators():
    r1=sample(clarify('get_inventory','warehouse')); r2=sample(abstain()); m=summarize([score(r1,canonical(r1['expected'])),score(r2,canonical(call('get_inventory',sku='X',warehouse='Y')))])
    assert m['clarification_accuracy']==1 and m['abstention_accuracy']==0 and m['false_call_on_noncall']==0.5 and m['tool_selection_accuracy'] is None

def test_deterministic_execution():
    row=sample(); assert execute(row['expected'],row['tools'])==execute(row['expected'],row['tools']); assert execute(abstain(),BASE_TOOLS)==[]

def test_prompt_does_not_leak_label():
    row=sample(); msg=make_messages(row); assert len(msg)==2 and msg[-1]['content']==row['question']; assert canonical(row['expected']) not in msg[0]['content']

class FakeTokenizer:
    eos_token='!'
    def apply_chat_template(self,messages,tokenize=False,add_generation_prompt=False,enable_thinking=False):
        return ''.join(x['role']+':'+x['content']+'\n' for x in messages)+('assistant:' if add_generation_prompt else '')
    def __call__(self,text,add_special_tokens=False): return {'input_ids':[ord(c) for c in text]}

def test_completion_only_mask_and_no_truncation():
    tok=FakeTokenizer(); msg=[{'role':'user','content':'hello'}]; row=training_example(tok,msg,abstain(),100)
    prefix='user:hello\nassistant:'; assert row['labels'][:len(prefix)]==[-100]*len(prefix); assert row['labels'][len(prefix):]==row['input_ids'][len(prefix):]
    with pytest.raises(ValueError): training_example(tok,msg,abstain(),2)

def test_missing_model_metadata(tmp_path):
    (tmp_path/'model.safetensors').write_bytes(b'placeholder')
    with pytest.raises(FileNotFoundError,match='config.json'): check_model(tmp_path)

def test_paired_comparison(tmp_path):
    meta={'row_ids':['1'],'few_shot_ids':[],'backend':'unsloth','dtype':'BF16','split':'test'}
    for name,correct in [('base',False),('after',True)]:
        d=tmp_path/name; d.mkdir(); (d/'summary.json').write_text(json.dumps({'metadata':meta,'metrics':{'exact_match':float(correct)}})); (d/'predictions.jsonl').write_text(json.dumps({'id':'1','exact_match':correct})+'\n')
    r=compare(tmp_path/'base',tmp_path/'after'); assert r['paired_exact_match']['delta_pp']==100
    p=tmp_path/'after'/'summary.json'; doc=json.loads(p.read_text()); doc['metadata']['backend']='peft'; p.write_text(json.dumps(doc));
    with pytest.raises(ValueError,match='backend'): compare(tmp_path/'base',tmp_path/'after')
