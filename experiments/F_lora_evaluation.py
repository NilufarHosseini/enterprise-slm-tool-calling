"""Evaluate the trained adapter with exactly the E settings."""
from common import *
from slm_demo.compare import compare

def main():
    require_root(); p=argparse.ArgumentParser(); backend_args(p); a=p.parse_args()
    adapter=OUT/'F-training/adapter'
    if not (adapter/'adapter_config.json').is_file(): raise SystemExit('No full adapter; run train_lora.py first.')
    for split in ('test','unseen'):
        base=check_baseline(a,split); out=OUT/f'F-lora-{split}'
        if not (out/'summary.json').exists(): run_module('slm_demo.evaluate',*evaluation_args(a,split,out),'--adapter',adapter)
        if Path(read_summary(out)['metadata']['adapter']).resolve()!=adapter.resolve(): raise SystemExit('F adapter path mismatch.')
        result=compare(base,out); write_json(OUT/f'E-vs-F-{split}.json',result); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
