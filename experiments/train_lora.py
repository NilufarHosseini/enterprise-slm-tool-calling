"""Training entry point: refuse to start before both E baselines exist."""
from common import *

def main():
    require_root(); p=argparse.ArgumentParser(); backend_args(p); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    for split in ('test','unseen'): check_baseline(a,split)
    args=['--backend',a.backend,'--model-dir',a.model_dir,'--max-length',a.max_length]
    if a.smoke:
        out=new_dir('F-training-smoke'); args+=['--out',out,'--limit',32,'--eval-limit',8,'--max-steps',4]
    else:
        out=OUT/'F-training'; args+=['--out',out,'--epochs',2,'--eval-limit',0]
    run_module('slm_demo.train',*args)
if __name__=='__main__': main()
