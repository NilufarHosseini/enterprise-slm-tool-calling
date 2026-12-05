"""Original BF16 baseline, before any adapter training."""
from common import *

def main():
    require_root(); p=argparse.ArgumentParser(); backend_args(p); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    if a.smoke:
        out=new_dir('E-smoke'); run_module('slm_demo.evaluate',*evaluation_args(a,'validation',out),'--limit',8); return
    for split in ('test','unseen'):
        out=OUT/f'E-base-{split}'
        if (out/'summary.json').exists():
            check_baseline(a,split); print('Existing complete baseline:',out); continue
        run_module('slm_demo.evaluate',*evaluation_args(a,split,out))
        check_baseline(a,split)
if __name__=='__main__': main()
