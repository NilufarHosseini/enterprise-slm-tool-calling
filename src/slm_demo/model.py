"""Local BF16 model loader and explicit completion-only training format."""
import os, json
from pathlib import Path
# Training/inference must never auto-fetch missing model files or send telemetry.
for key in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_DATASETS_OFFLINE','HF_HUB_DISABLE_TELEMETRY','UNSLOTH_DISABLE_STATISTICS','WANDB_DISABLED','DO_NOT_TRACK'):
    os.environ[key]='1' if key!='WANDB_DISABLED' else 'true'
DEFAULT_MODEL=Path.home()/'foundry-local-demo'/'models'/'unsloth'/'Qwen3.5-2B'

def check_model(path):
    p=Path(path).expanduser().resolve()
    if not p.is_dir(): raise FileNotFoundError(f'Model directory missing: {p}')
    missing=[n for n in ('config.json','tokenizer_config.json','tokenizer.json') if not (p/n).is_file()]
    indexes=list(p.glob('*.safetensors.index.json'))
    weights=list(p.glob('*.safetensors'))
    if not weights: missing.append('model weights (*.safetensors)')
    if any('-of-' in w.name for w in weights) and not indexes: missing.append('model.safetensors.index.json')
    for idx in indexes:
        names=set(json.loads(idx.read_text(encoding='utf-8'))['weight_map'].values())
        missing.extend(n for n in names if not (p/n).is_file())
    if missing: raise FileNotFoundError(f'Missing model files in {p}: {sorted(set(missing))}. See README for manual browser download.')
    return p

def load_model(path, max_length=1024, backend='unsloth', adapter=None, training=False, rank=16):
    p=check_model(path)
    if backend=='unsloth':
        # Import Unsloth before Transformers to allow its patches.
        from unsloth import FastModel
    import torch
    torch.manual_seed(42)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA PyTorch is required for this BF16 demo. See setup instructions.')
    if not torch.cuda.is_bf16_supported(): raise RuntimeError('GPU/PyTorch does not report BF16 support.')
    if backend=='unsloth':
        model,tok=FastModel.from_pretrained(model_name=str(p),max_seq_length=max_length,dtype=torch.bfloat16,load_in_4bit=False,load_in_16bit=True,full_finetuning=False,local_files_only=True)
        if training:
            model=FastModel.get_peft_model(model,finetune_vision_layers=False,finetune_language_layers=True,finetune_attention_modules=True,finetune_mlp_modules=True,r=rank,lora_alpha=rank*2,lora_dropout=0,bias='none',random_state=42,use_gradient_checkpointing='unsloth')
    elif backend=='peft':
        from transformers import AutoConfig, AutoTokenizer, AutoModelForImageTextToText, AutoModelForCausalLM
        config=AutoConfig.from_pretrained(p,local_files_only=True)
        cls=AutoModelForImageTextToText if getattr(config,'vision_config',None) is not None else AutoModelForCausalLM
        tok=AutoTokenizer.from_pretrained(p,local_files_only=True)
        model=cls.from_pretrained(p,local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
        if training:
            from peft import get_peft_model,LoraConfig
            suffixes={'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj','in_proj_qkv','in_proj_z','in_proj_b','in_proj_a','out_proj'}
            targets=[n for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and n.rsplit('.',1)[-1] in suffixes and not any(s in n.lower() for s in ('visual','vision'))]
            if not targets: raise RuntimeError('No matching language LoRA targets found.')
            model=get_peft_model(model,LoraConfig(r=rank,lora_alpha=rank*2,lora_dropout=0,bias='none',target_modules=targets,task_type='CAUSAL_LM'))
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            model.enable_input_require_grads()
    else: raise ValueError(backend)
    # Some Unsloth multimodal loaders return a processor, not a tokenizer.
    tokenizer=getattr(tok,'tokenizer',tok)
    if not getattr(tokenizer,'chat_template',None):
        template=getattr(tok,'chat_template',None)
        if template: tokenizer.chat_template=template
        else: raise RuntimeError('Missing chat template. Download chat_template.jinja / tokenizer config from the model repo.')
    if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
    if adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,str(Path(adapter).resolve()),is_trainable=False,local_files_only=True)
    if training:
        model.config.use_cache=False
        model.print_trainable_parameters()
    else:
        if backend=='unsloth': FastModel.for_inference(model)
        model.eval()
        model.config.use_cache=True
    return model,tokenizer,tok

def encode_prompt(tokenizer,messages):
    return tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)

def training_example(tokenizer,messages,expected,max_length):
    from .core import canonical
    prompt=encode_prompt(tokenizer,messages)
    full=tokenizer.apply_chat_template(messages+[{'role':'assistant','content':canonical(expected)}],tokenize=False,add_generation_prompt=False,enable_thinking=False)
    # Use the real Qwen template to align generation and training. Some versions
    # render completed assistant messages differently; explicitly append EOS if so.
    if not full.startswith(prompt): full=prompt+canonical(expected)+(tokenizer.eos_token or '')
    pids=tokenizer(prompt,add_special_tokens=False)['input_ids']
    ids=tokenizer(full,add_special_tokens=False)['input_ids']
    if ids[:len(pids)]!=pids:
        # Avoid BPE boundary drift: exact generation prefix followed by target tokens.
        ids=pids+tokenizer(full[len(prompt):],add_special_tokens=False)['input_ids']
    if len(ids)>max_length: raise ValueError(f'Example needs {len(ids)} tokens > max_length {max_length}; raise length, do not truncate labels.')
    if len(ids)<=len(pids): raise ValueError('No supervised completion tokens')
    return {'input_ids':ids,'attention_mask':[1]*len(ids),'labels':[-100]*len(pids)+ids[len(pids):]}

def predict(model,tokenizer,messages,max_length=1024,max_new_tokens=192):
    import torch,time
    prompt=encode_prompt(tokenizer,messages)
    inputs=tokenizer(prompt,return_tensors='pt',add_special_tokens=False)
    n=inputs['input_ids'].shape[-1]
    if n+max_new_tokens>max_length: raise ValueError(f'Prompt ({n}) + output budget exceeds context {max_length}')
    inputs={k:v.to(model.get_input_embeddings().weight.device) for k,v in inputs.items()}
    torch.cuda.synchronize(); start=time.perf_counter()
    with torch.inference_mode(): output=model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False,pad_token_id=tokenizer.pad_token_id,use_cache=True)
    torch.cuda.synchronize(); elapsed=time.perf_counter()-start
    tail=output[0,n:]; return tokenizer.decode(tail,skip_special_tokens=True),{'latency_s':elapsed,'prompt_tokens':n,'output_tokens':len(tail)}
