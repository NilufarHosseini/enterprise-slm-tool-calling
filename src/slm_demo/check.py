"""Check local training files and GPU before allocating a model."""
import argparse,shutil,subprocess
from .model import DEFAULT_MODEL,check_model

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model-dir',default=str(DEFAULT_MODEL)); a=p.parse_args()
    print('Model folder:',check_model(a.model_dir))
    print('Free disk GiB:',round(shutil.disk_usage(a.model_dir).free/2**30,1))
    import torch
    print('PyTorch:',torch.__version__,'CUDA wheel:',torch.version.cuda)
    if not torch.cuda.is_available(): raise SystemExit('No CUDA-enabled PyTorch GPU found.')
    print('GPU:',torch.cuda.get_device_name(0),'BF16:',torch.cuda.is_bf16_supported(),'free/total GiB:',tuple(round(x/2**30,2) for x in torch.cuda.mem_get_info()))
    if not torch.cuda.is_bf16_supported(): raise SystemExit('BF16 unavailable.')
    if shutil.which('nvidia-smi'): subprocess.run(['nvidia-smi'],check=False)
if __name__=='__main__': main()
