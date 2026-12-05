"""Contract, prompt, validation and deterministic, read-only mock tools."""
import json
from typing import Any
from hashlib import sha256

# Field descriptions and types are deliberately explicit; no hidden defaults.
TOOLS = {
    'get_sales_metrics': {'country':'string','year':'integer','quarter':'integer','metric':'string'},
    'get_inventory': {'sku':'string','warehouse':'string'},
    'get_pipeline_status': {'pipeline':'string','environment':'string'},
    'get_customer_orders': {'customer_id':'string','year':'integer'},
    'get_model_metrics': {'model':'string','metric':'string'},
    'search_documents': {'query':'string','department':'string'},
    'get_service_latency': {'service':'string','environment':'string'},
    'get_incident_status': {'incident_id':'string','region':'string'},
}
DESCRIPTIONS = {
    'get_sales_metrics':'Quarterly revenue or units sold by country.',
    'get_inventory':'Stock for an SKU at a warehouse.',
    'get_pipeline_status':'Data pipeline status in an environment.',
    'get_customer_orders':'Orders of a customer in a year.',
    'get_model_metrics':'Registered ML model accuracy, f1 or latency_ms.',
    'search_documents':'Search a department knowledge base (mock).',
    'get_service_latency':'Service latency in an environment.',
    'get_incident_status':'Incident status in a region.',
}
BASE_TOOLS = list(TOOLS)[:6]
UNSEEN_TOOLS = list(TOOLS)[6:]
SYSTEM = ('You are a read-only enterprise tool router. Return exactly one JSON object, '
          'without markdown or explanations. Use only listed tools. All fields are required; '
          'never guess missing values. Use call for one or more independent calls; '
          'use clarify when a supported request is missing required fields, and abstain '
          'for unsupported requests or writes. Preserve identifiers and normalize country names '
          'to English, environment to prod/dev/test, metrics to lowercase. '
          'Sales metric: revenue or units; quarter: integer 1-4. '
          'Model metric: accuracy, f1, or latency_ms. '
          'For clarify return field names, not values. For unsupported mixed requests abstain. '
          'Output forms: {"action":"call","calls":[{"tool":"name","arguments":{}}]} '
          'or {"action":"clarify","tool":"name","missing":["field"]} '
          'or {"action":"abstain"}. Calls are independent, not a dependent workflow.')

def canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'))

def make_messages(row, examples=()):
    schema = {name: {'description':DESCRIPTIONS[name], 'required':TOOLS[name]} for name in row['tools']}
    msg = [{'role':'system','content':SYSTEM + '\nAvailable tools: ' + canonical(schema)}]
    for ex in examples:
        msg += [{'role':'user','content':ex['question']}, {'role':'assistant','content':canonical(ex['expected'])}]
    return msg + [{'role':'user','content':row['question']}]

def call(tool, **args):
    return {'action':'call','calls':[{'tool':tool,'arguments':args}]}

def clarify(tool, *fields):
    return {'action':'clarify','tool':tool,'missing':list(fields)}

def abstain():
    return {'action':'abstain'}

def parse_output(text):
    # Strict JSON: no fenced output, no substring salvage, no duplicated keys/NaN.
    def pairs(items):
        d = {}
        for k,v in items:
            if k in d: raise ValueError('duplicate key')
            d[k] = v
        return d
    def reject(s): raise ValueError('non-finite number: '+s)
    obj = json.loads(text.strip(), object_pairs_hook=pairs, parse_constant=reject)
    if not isinstance(obj, dict): raise ValueError('expected object')
    return obj

def validate(obj, available):
    """Strict schema validation; raises ValueError on unsafe/invalid output."""
    def require(ok, msg):
        if not ok: raise ValueError(msg)
    require(isinstance(obj,dict), 'expected object')
    action = obj.get('action')
    if action == 'abstain':
        require(set(obj)=={'action'}, 'invalid abstain fields'); return
    if action == 'clarify':
        require(set(obj)=={'action','tool','missing'}, 'invalid clarify fields')
        t,m = obj['tool'],obj['missing']
        require(isinstance(t,str) and t in available and t in TOOLS,'unknown tool')
        require(isinstance(m,list) and bool(m) and all(isinstance(x,str) and x in TOOLS[t] for x in m),'invalid missing fields')
        require(len(m)==len(set(m)), 'duplicate missing fields'); return
    require(action=='call' and set(obj)=={'action','calls'},'invalid action')
    calls=obj['calls']
    require(isinstance(calls,list) and 1<=len(calls)<=3,'invalid call count')
    for c in calls:
        require(isinstance(c,dict) and set(c)=={'tool','arguments'},'invalid call fields')
        t,a=c['tool'],c['arguments']
        require(isinstance(t,str) and t in available and t in TOOLS,'unknown tool')
        require(isinstance(a,dict) and set(a)==set(TOOLS[t]),'missing or extra arguments')
        for k,kind in TOOLS[t].items():
            v=a[k]
            require((type(v) is int if kind=='integer' else isinstance(v,str) and bool(v.strip()) and len(v)<=300),'invalid type or value: '+k)
        if 'quarter' in a: require(1<=a['quarter']<=4,'invalid quarter')
        if 'year' in a: require(2000<=a['year']<=2100,'invalid year')
        if 'environment' in a: require(a['environment'] in {'prod','dev','test'},'invalid environment')
        if t=='get_sales_metrics': require(a['metric'] in {'revenue','units'},'invalid sales metric')
        if t=='get_model_metrics': require(a['metric'] in {'accuracy','f1','latency_ms'},'invalid model metric')
    require(len({canonical(c) for c in calls})==len(calls),'duplicate calls')

def normalized(obj):
    if obj['action']=='call': return {'action':'call','calls':sorted(obj['calls'],key=canonical)}
    if obj['action']=='clarify': return {**obj,'missing':sorted(obj['missing'])}
    return obj

def execute(obj, available):
    """Validated read-only fixture execution. No arbitrary code, SQL, files or network."""
    validate(obj,available)
    if obj['action']!='call': return []
    result=[]
    for c in obj['calls']:
        t,a=c['tool'],c['arguments']
        n=int(sha256(canonical(c).encode()).hexdigest()[:8],16)
        if t=='get_sales_metrics': value={'value':1000+n%100000,'unit':'EUR' if a['metric']=='revenue' else 'units'}
        elif t=='get_inventory': value={'on_hand':n%500,'unit':'items'}
        elif t=='get_pipeline_status': value={'status':['success','running','failed'][n%3]}
        elif t=='get_customer_orders': value={'order_count':n%100}
        elif t=='get_model_metrics': value={'value':round((50+n%50)/100,2) if a['metric']!='latency_ms' else 20+n%200}
        elif t=='search_documents': value={'hits':[{'title':a['department']+' handbook','excerpt':'Synthetic match for: '+a['query']}]}
        elif t=='get_service_latency': value={'p95_ms':50+n%700}
        else: value={'status':['open','investigating','resolved'][n%3]}
        result.append({'tool':t,'arguments':a,'result':value,'synthetic':True})
    return result
