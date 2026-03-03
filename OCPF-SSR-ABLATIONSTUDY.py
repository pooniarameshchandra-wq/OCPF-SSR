import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageFilter
import clip
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# =====================================================
# CONFIGURATION
# =====================================================
LEFT_DIR  = "datanew/left"
RIGHT_DIR = "datanew/right"
OUT_DIR   = "outputs_ablation"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE    = 256
ROI_SIZE    = 128
PATCH_SIZE  = 128
TOP_K       = 5
NUM_SAMPLES = 5
CLIP_BATCH  = 16

os.makedirs(OUT_DIR, exist_ok=True)

random.seed(42)
torch.manual_seed(42)

# =====================================================
# ABLATION DEFINITIONS
# =====================================================
ABLATIONS = {
    "A0_Baseline_ROI":        dict(residual=False, clip=False, cognition=False),
    "A1_Residual_SR":        dict(residual=True,  clip=False, cognition=False),
    "A2_Residual_CLIP":      dict(residual=True,  clip=True,  cognition=False),
    "A3_Full_VLM_SSR":       dict(residual=True,  clip=True,  cognition=True),
}

# =====================================================
# NORMALIZATION
# =====================================================
def normalize_tensor(img):
    img = img - img.min()
    img = img / (img.max() + 1e-8)
    return img.clamp(0,1)

# =====================================================
# LOAD CLIP
# =====================================================
clip_model, _ = clip.load("ViT-B/32", device=DEVICE)
clip_model.eval()

clip_norm = transforms.Normalize(
    mean=(0.48145466, 0.4578275, 0.40821073),
    std=(0.26862954, 0.26130258, 0.27577711)
)

txt_similar = clip.tokenize(["Similar regions in stereo images"]).to(DEVICE)
txt_clear   = clip.tokenize(["This region is clear"]).to(DEVICE)

# =====================================================
# IMAGE TRANSFORM
# =====================================================
img_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

# =====================================================
# ROI UTILITIES
# =====================================================
def get_center_roi(img, size):
    _, _, h, w = img.shape
    c = size // 2
    return (w//2-c, h//2-c, w//2+c, h//2+c)

def extract_roi(img, roi):
    x1,y1,x2,y2 = roi
    return img[:,:,y1:y2,x1:x2]

# =====================================================
# PATCH EXTRACTION
# =====================================================
def extract_patches(img):
    b,c,h,w = img.shape
    if h < PATCH_SIZE or w < PATCH_SIZE:
        img = F.pad(img,(0,PATCH_SIZE-w,0,PATCH_SIZE-h),mode="reflect")
    p = img.unfold(2,PATCH_SIZE,PATCH_SIZE).unfold(3,PATCH_SIZE,PATCH_SIZE)
    return p.contiguous().view(-1,c,PATCH_SIZE,PATCH_SIZE)

# =====================================================
# CLIP SIMILARITY
# =====================================================
@torch.no_grad()
def clip_similarity(patches, text):
    sims=[]
    for i in range(0,len(patches),CLIP_BATCH):
        b = clip_norm(F.interpolate(patches[i:i+CLIP_BATCH].to(DEVICE),(224,224)))
        imf = F.normalize(clip_model.encode_image(b),dim=-1)
        tf  = F.normalize(clip_model.encode_text(text),dim=-1)
        sims.append((imf@tf.T).view(-1).cpu())
    return torch.cat(sims)

# =====================================================
# SR MODEL (RESIDUAL)
# =====================================================
class DiffusionSR(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3,64,3,padding=1)
        self.conv2 = nn.Conv2d(64,3,3,padding=1)

    def forward(self,x):
        return self.conv2(F.relu(self.conv1(x)))

# =====================================================
# COGNITION REFINEMENT
# =====================================================
@torch.no_grad()
def cognition_refine(sr):
    p = extract_patches(sr)
    score = clip_similarity(p, txt_clear).mean().clamp(0.9,1.1)
    return normalize_tensor(sr * score)

# =====================================================
# SAVE 2×2 COMPARISON
# =====================================================
def save_comparison(l,r,g,s,path):
    def npimg(x): return x.squeeze().permute(1,2,0).cpu().numpy()
    fig,ax=plt.subplots(2,2,figsize=(8,8))
    ax[0,0].imshow(npimg(l)); ax[0,0].set_title("ROI Left"); ax[0,0].axis("off")
    ax[0,1].imshow(npimg(r)); ax[0,1].set_title("ROI Right"); ax[0,1].axis("off")
    ax[1,0].imshow(npimg(g)); ax[1,0].set_title("Ground Truth"); ax[1,0].axis("off")
    ax[1,1].imshow(npimg(s)); ax[1,1].set_title("SR Output"); ax[1,1].axis("off")
    plt.tight_layout(); plt.savefig(path,dpi=200); plt.close()

# =====================================================
# MAIN ABLATION LOOP
# =====================================================
model = DiffusionSR().to(DEVICE).eval()
files = random.sample(sorted(os.listdir(LEFT_DIR)), NUM_SAMPLES)

results = {}

for name_ab, cfg in ABLATIONS.items():
    print(f"\n=== {name_ab} ===")
    psnr_l, ssim_l = [], []
    ab_dir = os.path.join(OUT_DIR, name_ab)
    os.makedirs(ab_dir, exist_ok=True)

    for name in files:
        L = img_tf(Image.open(os.path.join(LEFT_DIR,name))).unsqueeze(0).to(DEVICE)
        R = img_tf(Image.open(os.path.join(RIGHT_DIR,name))).unsqueeze(0).to(DEVICE)

        roi = get_center_roi(L, ROI_SIZE)
        left, right = extract_roi(L,roi), extract_roi(R,roi)
        gt = left.clone()

        with torch.no_grad():
            if cfg["residual"]:
                sr = normalize_tensor(left + 0.1*model(left))
            else:
                sr = left.clone()

            if cfg["clip"]:
                lp, rp = extract_patches(left), extract_patches(right)
                w = (clip_similarity(lp,txt_similar).mean() +
                     clip_similarity(rp,txt_similar).mean())/2
                sr = normalize_tensor(sr * w)

            if cfg["cognition"]:
                sr = cognition_refine(sr)

        gt_np = gt.squeeze().permute(1,2,0).cpu().numpy()
        sr_np = sr.squeeze().permute(1,2,0).cpu().numpy()

        psnr_l.append(peak_signal_noise_ratio(gt_np,sr_np,data_range=1.0))
        ssim_l.append(structural_similarity(gt_np,sr_np,channel_axis=2,data_range=1.0))

        save_comparison(left,right,gt,sr,
            os.path.join(ab_dir,f"{name_ab}_{name}.png"))

    results[name_ab]=(np.mean(psnr_l),np.mean(ssim_l))
    print(f"{name_ab}: PSNR {results[name_ab][0]:.2f}, SSIM {results[name_ab][1]:.4f}")

# =====================================================
# FINAL ABLATION SUMMARY
# =====================================================
print("\n========== ABLATION SUMMARY ==========")
for k,(p,s) in results.items():
    print(f"{k:20s} | PSNR {p:.2f} | SSIM {s:.4f}")
print("=====================================")
