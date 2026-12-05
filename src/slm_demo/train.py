"""Completion-masked supervised BF16 LoRA training; no test data used."""
import argparse,json,os,time
from pathlib import Path
from .model import DEFAULT_MODEL,load_model,training_example
from .dataset import read_jsonl
from .core import make_messages

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model-dir',default=str(DEFAULT_MODEL)); p.add_argument('--data',default='data'); p.add_argument('--out',default='outputs/training'); p.add_argument('--backend',choices=['unsloth','peft'],default='unsloth'); p.add_argument('--max-length',type=int,default=1024); p.add_argument('--rank',type=int,default=16); p.add_argument('--epochs',type=float,default=2); p.add_argument('--max-steps',type=int,default=-1); p.add_argument('--limit',type=int,default=0); p.add_argument('--eval-limit',type=int,default=100); p.add_argument('--lr',type=float,default=2e-4); p.add_argument('--mlflow',action='store_true'); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if (out/'adapter'/'adapter_config.json').exists(): raise SystemExit('Output already contains an adapter. Choose a new --out to avoid overwriting an experiment.')
    model,tok,processor=load_model(a.model_dir,a.max_length,a.backend,training=True,rank=a.rank)
    import torch
    from transformers import Trainer,TrainingArguments,set_seed
    from datasets import Dataset
    set_seed(42)
    torch.cuda.reset_peak_memory_stats()
    root=Path(a.data); train=read_jsonl(root/'train.jsonl'); val=read_jsonl(root/'validation.jsonl')
    if a.limit: train=train[:a.limit]
    if a.eval_limit: val=val[:a.eval_limit]
    def tokenize(rows): return Dataset.from_list([training_example(tok,make_messages(r),r['expected'],a.max_length) for r in rows])
    train_ds,val_ds=tokenize(train),tokenize(val)
    def collate(rows):
        width=max(len(r['input_ids']) for r in rows)
        return {k:torch.tensor([list(r[k])+[fill]*(width-len(r[k])) for r in rows],dtype=torch.long) for k,fill in [('input_ids',tok.pad_token_id),('attention_mask',0),('labels',-100)]}
    mlflow_run=None
    if a.mlflow:
        import mlflow
        mlflow.set_tracking_uri((out/'mlruns').resolve().as_uri()); mlflow.set_experiment('local-tool-calling'); mlflow_run=mlflow.start_run(); mlflow.log_params(vars(a))
    args=TrainingArguments(output_dir=str(out/'checkpoints'),per_device_train_batch_size=1,per_device_eval_batch_size=1,gradient_accumulation_steps=4,learning_rate=a.lr,num_train_epochs=a.epochs,max_steps=a.max_steps,bf16=True,fp16=False,optim='adamw_torch',warmup_steps=0.05,logging_steps=5,eval_strategy='steps',eval_steps=50,save_strategy='steps',save_steps=50,save_total_limit=2,load_best_model_at_end=False,prediction_loss_only=True,remove_unused_columns=False,report_to=[],seed=42,dataloader_num_workers=0)
    trainer=Trainer(model=model,args=args,train_dataset=train_ds,eval_dataset=val_ds,data_collator=collate)
    start=time.perf_counter()
    try:
        trainer.train(); val_metrics=trainer.evaluate()
        model.save_pretrained(out/'adapter'); tok.save_pretrained(out/'adapter')
        if processor is not tok: processor.save_pretrained(out/'adapter')
        stats={'config':vars(a),'train_examples':len(train),'validation_examples':len(val),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'total_parameters':sum(p.numel() for p in model.parameters()),'duration_s':time.perf_counter()-start,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'validation':val_metrics,'log_history':trainer.state.log_history}
        (out/'training_metrics.json').write_text(json.dumps(stats,indent=2,default=str),encoding='utf-8')
        if mlflow_run:
            mlflow.log_metrics({'duration_s':stats['duration_s'],'peak_allocated_gib':stats['peak_allocated_gib'],'eval_loss':val_metrics['eval_loss']}); mlflow.log_artifact(str(out/'training_metrics.json'))
        print(f'Adapter saved to {out / "adapter"}')
    finally:
        if mlflow_run: mlflow.end_run()
if __name__=='__main__': main()
