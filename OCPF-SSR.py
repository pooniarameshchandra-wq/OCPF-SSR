import os
import csv
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageDraw
import clip
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
def vlm_patches(LD,RD,GT,OT):

# =====================================================
# CONFIGURATION
# =====================================================
    LEFT_DIR  = LD
    RIGHT_DIR = RD
    GT_DIR    = GT
    OUT_DIR   = OT

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    IMG_SIZE   = 256
    ROI_SIZE   = 128
    PATCH_SIZE = 128
    TOP_K      = 5
    EPOCHS     = 2
    LR         = 1e-4

    random.seed(42)
    torch.manual_seed(42)

    # =====================================================
    # OUTPUT DIRECTORIES
    # =====================================================
    for d in [
        "roi_left", "roi_right", "roi_gt", "sr",
        "overlay", "side_by_side", "clip_topk",
        "full_sr", "metrics"
    ]:
        os.makedirs(os.path.join(OUT_DIR, d), exist_ok=True)

    # =====================================================
    # UTILITIES
    # =====================================================
    def normalize_tensor(x):
        x = x - x.min()
        x = x / (x.max() + 1e-8)
        return x.clamp(0,1)

    def save_tensor(t, path):
        if t.dim() == 4:
            t = t.squeeze(0)
        img = (t.detach().cpu().clamp(0,1) * 255).byte()
        img = img.permute(1,2,0).numpy()
        Image.fromarray(img).save(path)

    def get_center_roi(img, size):
        _,_,h,w = img.shape
        cx, cy = w//2, h//2
        half = size//2
        return (cx-half, cy-half, cx+half, cy+half)

    def extract_roi(img, roi):
        x1,y1,x2,y2 = roi
        return img[:,:,y1:y2,x1:x2]

    # =====================================================
    # IMAGE TRANSFORM
    # =====================================================
    img_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor()
    ])

    # =====================================================
    # CLIP SETUP
    # =====================================================
    clip_model, _ = clip.load("ViT-B/32", device=DEVICE)
    clip_model.eval()

    clip_norm = transforms.Normalize(
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711)
    )

    text_token = clip.tokenize(
        ["similar region in stereo images"]
    ).to(DEVICE)

    # =====================================================
    # SAFE CLIP TOP-K PATCH EXTRACTION
    # =====================================================
    @torch.no_grad()

    def clip_topk_patches(img, k):

        patches, coords = [], []
        _,_,h,w = img.shape

        for y in range(0, h-PATCH_SIZE+1, PATCH_SIZE):
            for x in range(0, w-PATCH_SIZE+1, PATCH_SIZE):
                patches.append(img[:,:,y:y+PATCH_SIZE,x:x+PATCH_SIZE])
                coords.append((x,y))

        if len(patches) == 0:
            return [], []

        patches = torch.cat(patches, dim=0).to(DEVICE)

        feats = clip_model.encode_image(
            clip_norm(F.interpolate(patches, (224,224))))

        txt_f = clip_model.encode_text(text_token)

        sims = (
            F.normalize(feats, dim=-1)
            @ F.normalize(txt_f, dim=-1).T
        ).squeeze()

        if sims.dim() == 0:
            sims = sims.unsqueeze(0)

        k = min(k, sims.numel())
        idx = torch.topk(sims, k).indices

        if idx.dim() == 0:
            idx = idx.unsqueeze(0)

        idx = idx.tolist()
        return [patches[i] for i in idx], [coords[i] for i in idx]

    # =====================================================
    # SR MODEL
    # =====================================================

    class DiffusionSR(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3,64,3,1,1),
                nn.ReLU(True),
                nn.Conv2d(64,64,3,1,1),
                nn.ReLU(True),
                nn.Conv2d(64,3,3,1,1)
            )

        def forward(self,x):
            return self.net(x)

    # =====================================================
    # TRAINING
    # =====================================================
    def train(model, optimizer):
        model.train()
        files = sorted(os.listdir(LEFT_DIR))

        for ep in range(EPOCHS):
            for name in files:
                left = img_tf(Image.open(f"{LEFT_DIR}/{name}")).unsqueeze(0).to(DEVICE)
                gt   = img_tf(Image.open(f"{GT_DIR}/{name}")).unsqueeze(0).to(DEVICE)

                roi = get_center_roi(left, ROI_SIZE)
                l_roi = extract_roi(left, roi)
                g_roi = extract_roi(gt, roi)

                sr = l_roi + 0.02 * model(l_roi)
                loss = F.l1_loss(sr, g_roi)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            print(f"Epoch {ep+1}/{EPOCHS} completed")

    # =====================================================
    # EVALUATION + VISUALIZATION + METRICS
    # =====================================================
    def evaluate(model):
        model.eval()
        rows, psnr_list, ssim_list = [], [], []

        for name in sorted(os.listdir(LEFT_DIR)):
            left_img  = Image.open(f"{LEFT_DIR}/{name}").convert("RGB")
            right_img = Image.open(f"{RIGHT_DIR}/{name}").convert("RGB")
            gt_img    = Image.open(f"{GT_DIR}/{name}").convert("RGB")

            left  = img_tf(left_img).unsqueeze(0).to(DEVICE)
            right = img_tf(right_img).unsqueeze(0).to(DEVICE)
            gt    = img_tf(gt_img).unsqueeze(0).to(DEVICE)

            roi = get_center_roi(left, ROI_SIZE)
            l_roi = extract_roi(left, roi)
            r_roi = extract_roi(right, roi)
            g_roi = extract_roi(gt, roi)

            with torch.no_grad():
                sr = normalize_tensor(l_roi + 0.02 * model(l_roi))

            # ---------------- SAVE IMAGES ----------------
            save_tensor(l_roi, f"{OUT_DIR}/roi_left/{name}")
            save_tensor(r_roi, f"{OUT_DIR}/roi_right/{name}")
            save_tensor(g_roi, f"{OUT_DIR}/roi_gt/{name}")
            save_tensor(sr,    f"{OUT_DIR}/sr/{name}")

            # ---------------- METRICS ----------------
            gt_np = g_roi.squeeze().permute(1,2,0).cpu().numpy()
            sr_np = sr.squeeze().permute(1,2,0).cpu().numpy()

            psnr = peak_signal_noise_ratio(gt_np, sr_np, data_range=1.0)
            ssim = structural_similarity(gt_np, sr_np, channel_axis=2, data_range=1.0)

            psnr_list.append(psnr)
            ssim_list.append(ssim)
            rows.append([name, psnr, ssim])

            # ---------------- ROI OVERLAY ----------------
            overlay = left_img.copy()
            draw = ImageDraw.Draw(overlay)
            draw.rectangle(roi, outline="red", width=2)
            overlay.save(f"{OUT_DIR}/overlay/{name}")

            # ---------------- SIDE BY SIDE ----------------
            sb = Image.new("RGB",(ROI_SIZE*4, ROI_SIZE))
            sb.paste(Image.open(f"{OUT_DIR}/roi_left/{name}"), (0,0))
            sb.paste(Image.open(f"{OUT_DIR}/roi_right/{name}"), (ROI_SIZE,0))
            sb.paste(Image.open(f"{OUT_DIR}/roi_gt/{name}"), (ROI_SIZE*2,0))
            sb.paste(Image.open(f"{OUT_DIR}/sr/{name}"), (ROI_SIZE*3,0))
            sb.save(f"{OUT_DIR}/side_by_side/{name}")

            # ---------------- CLIP TOP-K ----------------
            patches,_ = clip_topk_patches(l_roi, TOP_K)
            if len(patches) > 0:
                clip_img = Image.new("RGB",(PATCH_SIZE*len(patches), PATCH_SIZE))
                for i,p in enumerate(patches):
                    save_tensor(p, f"{OUT_DIR}/clip_topk/_tmp.png")
                    clip_img.paste(
                        Image.open(f"{OUT_DIR}/clip_topk/_tmp.png"),
                        (i*PATCH_SIZE,0)
                    )
                clip_img.save(f"{OUT_DIR}/clip_topk/{name}")

            # ---------------- FULL IMAGE SR ----------------
            full_sr = left.clone()
            x1,y1,x2,y2 = roi
            full_sr[:,:,y1:y2,x1:x2] = sr
            save_tensor(full_sr, f"{OUT_DIR}/full_sr/{name}")

        # ================= SAVE METRICS =================
        avg_psnr = sum(psnr_list)/len(psnr_list)
        avg_ssim = sum(ssim_list)/len(ssim_list)

        with open(f"{OUT_DIR}/metrics/psnr_ssim_per_image.csv","w",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Image","PSNR(dB)","SSIM"])
            writer.writerows(rows)

        with open(f"{OUT_DIR}/metrics/psnr_ssim_summary.txt","w") as f:
            f.write(f"Average PSNR : {avg_psnr:.3f} dB\n")
            f.write(f"Average SSIM : {avg_ssim:.4f}\n")

        print("\n=========== FINAL METRICS ===========")
        print(f"Average PSNR : {avg_psnr:.3f} dB")
        print(f"Average SSIM : {avg_ssim:.4f}")
        print("===================================")

    # =====================================================
    # RUN
    # =====================================================
    model = DiffusionSR().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print("🔹 Training SR model...")
    train(model, optimizer)

    print("🔹 Evaluating, saving images & metrics...")
    evaluate(model)

    print("✅ PIPELINE COMPLETED SUCCESSFULLY")
