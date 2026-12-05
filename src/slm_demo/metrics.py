"""Deterministic scoring without an LLM judge."""
from collections import Counter
from .core import parse_output, validate, normalized, execute

def score(row, text):
    exp=row['expected']; out={'id':row['id'],'category':row['category'],'expected':exp,'question':row['question'],'raw_output':text,'json_valid':False,'schema_valid':False,'action_correct':False,'tool_correct':False,'arguments_correct':False,'exact_match':False,'execution_success':False,'task_success':False,'hallucinated_tool':False,'prediction':None,'error':None}
    try: obj=parse_output(text); out['json_valid']=True; out['prediction']=obj
    except (ValueError,TypeError) as e: out['error']=str(e); return out
    out['action_correct']=obj.get('action')==exp['action']
    calls=obj.get('calls')
    names=[c.get('tool') for c in calls if isinstance(c,dict)] if isinstance(calls,list) else []
    if 'tool' in obj: names.append(obj['tool'])
    out['hallucinated_tool']=any(not isinstance(n,str) or n not in row['tools'] for n in names)
    try: validate(obj,row['tools']); out['schema_valid']=True
    except ValueError as e: out['error']=str(e); return out
    out['exact_match']=normalized(obj)==normalized(exp)
    if exp['action']=='call' and obj['action']=='call':
        out['tool_correct']=Counter(c['tool'] for c in obj['calls'])==Counter(c['tool'] for c in exp['calls'])
        out['arguments_correct']=out['exact_match']
    elif exp['action']=='clarify' and obj['action']=='clarify': out['tool_correct']=obj['tool']==exp['tool']
    if obj['action']=='call':
        try: out['tool_results']=execute(obj,row['tools']); out['execution_success']=True
        except ValueError as e: out['error']=str(e)
    out['task_success']=out['exact_match'] and (exp['action']!='call' or out['execution_success'])
    return out

def summarize(rows):
    def rate(items,key): return sum(bool(x[key]) for x in items)/len(items) if items else None
    calls=[r for r in rows if r['expected']['action']=='call']; clar=[r for r in rows if r['expected']['action']=='clarify']; abst=[r for r in rows if r['expected']['action']=='abstain']; predicted_calls=[r for r in rows if isinstance(r['prediction'],dict) and r['prediction'].get('action')=='call']
    keys=['json_valid','schema_valid','action_correct','exact_match','task_success','hallucinated_tool']
    result={'n':len(rows),**{k:rate(rows,k) for k in keys},'tool_selection_accuracy':rate(calls,'tool_correct'),'argument_exact_accuracy':rate(calls,'arguments_correct'),'execution_success_given_predicted_call':rate(predicted_calls,'execution_success'),'clarification_accuracy':rate(clar,'exact_match'),'abstention_accuracy':rate(abst,'exact_match'),'false_call_on_noncall':sum(isinstance(r['prediction'],dict) and r['prediction'].get('action')=='call' for r in clar+abst)/len(clar+abst) if clar+abst else None,'denominators':{'expected_calls':len(calls),'expected_clarify':len(clar),'expected_abstain':len(abst),'predicted_calls':len(predicted_calls)}}
    result['by_category']={c:{'n':len(group),'exact_match':rate(group,'exact_match')} for c in sorted({r['category'] for r in rows}) if (group:=[r for r in rows if r['category']==c])}
    timings=[r['latency_s'] for r in rows if 'latency_s' in r]; result['mean_latency_s']=sum(timings)/len(timings) if timings else None
    return result
