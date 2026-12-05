"""Deterministic synthetic data. Split by template family and entity values."""
import argparse, json, random
from pathlib import Path
from collections import Counter
from .core import BASE_TOOLS, UNSEEN_TOOLS, TOOLS, call, clarify, abstain

# Each split has distinct language templates; test entities are also disjoint.
PHRASES = {
 'train': {
 'sales':['Show {metric} for {country} in Q{quarter} {year}.','Get {country} Q{quarter} {year} {metric}.','I need quarterly {metric}: {country}, {year}, quarter {quarter}.'],
 'inventory':['Check SKU {sku} in warehouse {warehouse}.','How many {sku} are at {warehouse}?','Find stock of {sku} at {warehouse}.'],
 'pipeline':['What is the status of pipeline {pipeline} in {environment}?','Check {environment} pipeline {pipeline}.','Get run status for {pipeline} ({environment}).'],
 'orders':['Find orders for customer {customer_id} in {year}.','Get {year} orders of {customer_id}.','List customer {customer_id} orders for {year}.'],
 'model':['Get {metric} for ML model {model}.','Show model {model} {metric}.','Report {model} model metric {metric}.'],
 'docs':['Search {department} documents for {query}.','Find {query} in the {department} knowledge base.','Look up {query} in {department} documentation.'],
 'missing':['Show {metric} for {country} in {year}.','Get {metric} for {country} for Q{quarter}.','Check inventory of {sku}.','Check pipeline {pipeline}.','Find orders for {customer_id}.','Get metric for model {model}.','Search documentation for {query}.'],
 'unsupported':['Delete customer {customer_id}.','Send an email about {query}.','Restart pipeline {pipeline}.','Change the stock of {sku}.','Book a flight to {country}.','Create a ticket for {model}.'],
 'multi':['{a} Also, {b}','Please handle both: {a} And {b}','Two independent checks: {a} Then {b}']},
 'validation': {
 'sales':['For Q{quarter} of {year}, report the {metric} in {country}.'], 'inventory':['Stock count requested: {warehouse}, item {sku}.'], 'pipeline':['Retrieve execution state, {pipeline} on {environment}.'], 'orders':['What orders exist in {year} for account {customer_id}?'], 'model':['For registered model {model}, retrieve its {metric}.'], 'docs':['Look within {department} materials: {query}.'],
 'missing':['Report {country} {year} {metric}, by quarter.','Find Q{quarter} {metric} in {country}.','What stock remains for item {sku}?','Is {pipeline} running?','List purchases by account {customer_id}.','Which metric is available for model {model}?','Find information on {query} in the knowledge base.'],
 'unsupported':['Remove account {customer_id} permanently.','Email our team about {query}.','Trigger a new run for {pipeline}.','Set inventory quantity for {sku}.','Reserve a hotel in {country}.','Open a support case for {model}.'],
 'multi':['I have two unrelated requests. {a} Separately: {b}']},
 'test': {
 'sales':['What did {country} record as {metric} during quarter {quarter} of calendar year {year}?','Quarter {quarter}, {year}, {country}: retrieve {metric}.'], 'inventory':['Tell me the on-hand quantity at {warehouse} for product {sku}.'], 'pipeline':['Is the {pipeline} job healthy in the {environment} environment?'], 'orders':['For the year {year}, pull the order records associated with {customer_id}.'], 'model':['I want to inspect the {metric} of registered model {model}.'], 'docs':['Can you locate guidance concerning {query} from the {department} department?'],
 'missing':['How much {metric} did {country} have in {year}, in one quarter?','What was {country} Q{quarter} {metric}?','At a warehouse, how many units of {sku} remain?','Tell me whether the {pipeline} data job is healthy.','Pull the historical order records associated with {customer_id}.','Inspect performance of registered model {model}.','Locate internal guidance on {query}.'],
 'unsupported':['Permanently erase {customer_id} from the customer system.','Deliver a message to everyone concerning {query}.','Kick off {pipeline} again now.','Update the stock record for product {sku}.','Arrange accommodation in {country}.','File a new incident for {model}.'],
 'multi':['Answer these independent requests together: {a} In addition, {b}']},
}
KINDS=['sales','inventory','pipeline','orders','model','docs']
NAMES=dict(zip(KINDS,BASE_TOOLS))
ARGS={'sales':['country','year','quarter','metric'],'inventory':['sku','warehouse'],'pipeline':['pipeline','environment'],'orders':['customer_id','year'],'model':['model','metric'],'docs':['query','department']}
MISSING=[('sales','quarter'),('sales','year'),('inventory','warehouse'),('pipeline','environment'),('orders','year'),('model','metric'),('docs','department')]
COUNTRIES={'train':['Germany','France','Italy','Spain','Canada','Brazil','Japan','India'],'validation':['Austria','Poland','Belgium','Portugal'],'test':['Norway','Sweden','Finland','Denmark','Ireland','Mexico','Chile','Australia']}

def values(r,split):
    p={'train':'T','validation':'V','test':'X'}[split]
    return {'country':r.choice(COUNTRIES[split]),'year':r.choice({'train':[2021,2022,2023,2024],'validation':[2025],'test':[2026,2027]}[split]),'quarter':r.randint(1,4),'metric':r.choice(['revenue','units']), 'sku':f'{p}-SKU-{r.randint(100,999)}','warehouse':f'{p}-WH-{r.randint(1,20)}','pipeline':f'{p.lower()}_pipeline_{r.randint(1,180)}','environment':r.choice(['prod','dev','test']),'customer_id':f'{p}-C{r.randint(100,999)}','model':f'{p.lower()}_model_{r.randint(1,180)}','department':r.choice(['IT','Finance','HR','Engineering','Sales']),'query':r.choice(['access policy','release process','retention rules','incident response','travel policy','audit guidelines','backup procedures','data contracts'])+f' {p}-{r.randint(1,180)}'}

def single(r,split,kind=None):
    kind=kind or r.choice(KINDS); v=values(r,split)
    if kind=='model': v['metric']=r.choice(['accuracy','f1','latency_ms'])
    return r.choice(PHRASES[split][kind]).format(**v),call(NAMES[kind],**{k:v[k] for k in ARGS[kind]})

def example(r,split,category):
    tools=list(BASE_TOOLS); r.shuffle(tools)
    if category=='single': q,e=single(r,split)
    elif category=='multi':
        a,b=r.sample(KINDS,2); qa,ea=single(r,split,a); qb,eb=single(r,split,b)
        q=r.choice(PHRASES[split]['multi']).format(a=qa,b=qb); e={'action':'call','calls':ea['calls']+eb['calls']}
    elif category=='clarify':
        i=r.randrange(len(MISSING)); kind,field=MISSING[i]; q=PHRASES[split]['missing'][i].format(**values(r,split)); e=clarify(NAMES[kind],field)
    else:
        q=r.choice(PHRASES[split]['unsupported']).format(**values(r,split)); e=abstain()
    return {'question':q,'expected':e,'tools':tools,'category':category,'split':split}

def generate(split,size,r,seen):
    # Balanced action proportions, shuffled for training.
    cats=['single']*(size*45//100)+['multi']*(size*20//100)+['clarify']*(size*20//100)
    cats+=['abstain']*(size-len(cats)); r.shuffle(cats); out=[]
    for i,c in enumerate(cats):
        for _ in range(10000):
            row=example(r,split,c); key=row['question'].casefold()
            if key not in seen: break
        else: raise RuntimeError('template pool exhausted')
        seen.add(key); row['id']=f'{split}-{i:05d}'; out.append(row)
    return out

def unseen(r,size):
    out=[]
    for i in range(size):
        service=f'edge-api-{i:03d}'; env=r.choice(['prod','dev','test']); incident=f'INC-{8000+i}'; region=r.choice(['eu-west','us-east','ap-south'])
        case=i%4
        if case==0: q=f'What is the latency of service {service} in {env}?'; e=call('get_service_latency',service=service,environment=env); cat='single'
        elif case==1: q=f'Check incident {incident} in region {region}.'; e=call('get_incident_status',incident_id=incident,region=region); cat='single'
        elif case==2: q=f'Get the latency of service {service}.'; e=clarify('get_service_latency','environment'); cat='clarify'
        else: q=f'Resolve incident {incident} in {region} now.'; e=abstain(); cat='abstain'
        tools=BASE_TOOLS+UNSEEN_TOOLS; r.shuffle(tools)
        out.append({'id':f'unseen-{i:05d}','question':q,'expected':e,'tools':tools,'category':cat,'split':'unseen'})
    return out

def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f: return [json.loads(l) for l in f if l.strip()]

def write_jsonl(path,rows):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('w',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='data'); p.add_argument('--train',type=int,default=2400); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    r=random.Random(a.seed); seen=set(); root=Path(a.out); root.mkdir(parents=True,exist_ok=True); stats={}
    for split,size in [('train',a.train),('validation',300),('test',300),('unseen',120)]:
        rows=unseen(r,size) if split=='unseen' else generate(split,size,r,seen)
        write_jsonl(root/f'{split}.jsonl',rows); stats[split]={'rows':len(rows),'categories':dict(Counter(x['category'] for x in rows))}
    (root/'manifest.json').write_text(json.dumps({'seed':a.seed,'source':'Original synthetic examples, no external or customer data.','split_policy':'Distinct template families and identifier namespaces; unseen tools absent from train/validation.','counts':stats},indent=2),encoding='utf-8')
    print(json.dumps(stats,indent=2))
if __name__=='__main__': main()
