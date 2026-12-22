# Stable Diffusion inpainting (DreamShaper 8 inpainting + LCM LoRA) on the processor
import torch,numpy as np,cv2,os,time
from diffusers import AutoPipelineForInpainting,LCMScheduler
from PIL import Image
os.environ.setdefault('HF_HOME','/home/claude/work/hf'); torch.set_num_threads(2); P=None
def pipe():
    global P
    if P is None:
        P=AutoPipelineForInpainting.from_pretrained('Lykon/dreamshaper-8-inpainting',torch_dtype=torch.bfloat16,safety_checker=None,variant='fp16',use_safetensors=True)
        P.scheduler=LCMScheduler.from_config(P.scheduler.config); P.load_lora_weights('latent-consistency/lcm-lora-sdv1-5'); P.fuse_lora(); P.set_progress_bar_config(disable=True); P.unet.to(memory_format=torch.channels_last)
    return P
def paint(img,mask,prompt,seed=1,steps=6,g=1.5,strength=1.0):
    h,w=img.shape[:2]
    with torch.no_grad(): y=pipe()(prompt=prompt,image=Image.fromarray(img),mask_image=Image.fromarray((mask>0).astype(np.uint8)*255),height=h,width=w,num_inference_steps=steps,guidance_scale=g,strength=strength,generator=torch.Generator().manual_seed(seed)).images[0]
    return np.array(y)
