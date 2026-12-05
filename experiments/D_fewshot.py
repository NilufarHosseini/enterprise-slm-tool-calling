"""Few-shot ablation: same API and token budget as B, four train-only examples."""
from common import *

def main():
    require_root()
    examples=few_shot_examples(); rows=balanced_samples()
    out=new_dir('D-fewshot')
    print('Training examples:',[r['id'] for r in examples])
    run_lm(out,rows,openai_generate,examples,metadata={'runtime':'LM Studio OpenAI','thinking_requested':'original/default; restore thinking ON before running'})
if __name__=='__main__': main()
