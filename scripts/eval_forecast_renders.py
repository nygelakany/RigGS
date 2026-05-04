import os
import sys
import torch
import numpy as np
import json
import csv
from tqdm import tqdm
from argparse import ArgumentParser
from PIL import Image
import torchvision.transforms.functional as tf

# Add the project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.image_utils import psnr, mse
from piq import ssim, LPIPS

def load_image(path):
    img = Image.open(path).convert('RGB')
    img = tf.to_tensor(img).cuda()
    return img

def main():
    parser = ArgumentParser(description="Evaluate forecast renders against RigGS GT renders")
    parser.add_argument("--pred_dir", type=str, required=True, help="Directory with forecasted renders")
    parser.add_argument("--model_path", type=str, required=True, help="Path to RigGS model directory")
    parser.add_argument("--iteration", type=int, default=-1, help="Iteration of GT renders")
    parser.add_argument("--future_start", type=int, default=160, help="Starting index of future frames")
    parser.add_argument("--future_count", type=int, default=40, help="Number of future frames")
    parser.add_argument("--output_json", type=str, required=True, help="Path to save metrics JSON")
    parser.add_argument("--output_csv", type=str, required=True, help="Path to save metrics CSV")
    parser.add_argument("--comp_dir", type=str, default=None, help="Directory to save comparison images")

    args = parser.parse_args()

    # 1. Locate GT renders
    if args.iteration == -1:
        # Try to find the highest iteration
        from utils.system_utils import searchForMaxIteration
        iter_test = searchForMaxIteration(os.path.join(args.model_path, "test"))
        iter_train = searchForMaxIteration(os.path.join(args.model_path, "train"))
        iteration = max(iter_test if iter_test else 0, iter_train if iter_train else 0)
    else:
        iteration = args.iteration

    print(f"[*] Using iteration: {iteration}")

    gt_search_dirs = [
        os.path.join(args.model_path, "train", f"ours_{iteration}", "renders"),
        os.path.join(args.model_path, "test", f"ours_{iteration}", "renders"),
    ]

    gt_dir = None
    for d in gt_search_dirs:
        if os.path.exists(d):
            # Check if it has enough images
            files = [f for f in os.listdir(d) if f.endswith(".png") and not f.endswith("_rig.png")]
            if len(files) > 0:
                gt_dir = d
                break
    
    if gt_dir is None:
        print(f"Error: Could not find GT render directory. Searched: {gt_search_dirs}")
        return

    print(f"[*] Found GT directory: {gt_dir}")

    # 2. Match frames
    matched_pairs = []
    for i in range(args.future_count):
        pred_idx = i
        gt_idx = args.future_start + i
        
        pred_file = os.path.join(args.pred_dir, f"frame_{pred_idx:04d}.png")
        gt_file = os.path.join(gt_dir, f"{gt_idx:05d}.png") # RigGS uses 5 digits padding for train/test renders
        
        if os.path.exists(pred_file) and os.path.exists(gt_file):
            matched_pairs.append((pred_file, gt_file, gt_idx))
        else:
            if not os.path.exists(pred_file):
                print(f"Warning: Missing predicted frame {pred_file}")
            if not os.path.exists(gt_file):
                print(f"Warning: Missing GT frame {gt_file}")

    if len(matched_pairs) == 0:
        print("Error: No matched frames found.")
        return

    print(f"[*] Matched {len(matched_pairs)} frames.")

    # 3. Initialize metrics
    lpips_fn = LPIPS().cuda()
    
    all_metrics = []
    
    if args.comp_dir:
        os.makedirs(args.comp_dir, exist_ok=True)

    print("[*] Computing metrics...")
    for pred_path, gt_path, idx in tqdm(matched_pairs):
        pred_img = load_image(pred_path)
        gt_img = load_image(gt_path)
        
        # Ensure sizes match
        if pred_img.shape != gt_img.shape:
            # Resize pred to gt if different
            pred_img = torch.nn.functional.interpolate(pred_img.unsqueeze(0), size=gt_img.shape[1:], mode='bilinear', align_corners=False).squeeze(0)

        p = psnr(pred_img.unsqueeze(0), gt_img.unsqueeze(0)).item()
        s = ssim(pred_img.unsqueeze(0), gt_img.unsqueeze(0), data_range=1.0).item()
        l = lpips_fn(pred_img.unsqueeze(0), gt_img.unsqueeze(0)).item()
        
        all_metrics.append({
            "frame": idx,
            "psnr": p,
            "ssim": s,
            "lpips": l
        })
        
        if args.comp_dir and (idx % 5 == 0 or idx == args.future_start):
            # Save comparison
            # Predicted | GT | Error Map
            error_map = torch.abs(pred_img - gt_img).mean(dim=0, keepdim=True)
            error_map = error_map / (error_map.max() + 1e-5)
            # Apply colormap? Just grayscale for now.
            
            comp = torch.cat([pred_img, gt_img, error_map.repeat(3, 1, 1)], dim=2)
            tf.to_pil_image(comp.cpu()).save(os.path.join(args.comp_dir, f"comp_{idx:05d}.png"))

    # 4. Aggregate metrics
    mean_psnr = np.mean([m["psnr"] for m in all_metrics])
    mean_ssim = np.mean([m["ssim"] for m in all_metrics])
    mean_lpips = np.mean([m["lpips"] for m in all_metrics])
    
    min_psnr = np.min([m["psnr"] for m in all_metrics])
    max_psnr = np.max([m["psnr"] for m in all_metrics])
    
    worst_idx = all_metrics[np.argmin([m["psnr"] for m in all_metrics])]["frame"]

    summary = {
        "mean_psnr": float(mean_psnr),
        "mean_ssim": float(mean_ssim),
        "mean_lpips": float(mean_lpips),
        "min_psnr": float(min_psnr),
        "max_psnr": float(max_psnr),
        "worst_frame_idx": int(worst_idx),
        "num_frames": len(all_metrics)
    }

    # 5. Save results
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(summary, f, indent=2)
        
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "psnr", "ssim", "lpips"])
        writer.writeheader()
        writer.writerows(all_metrics)

    print("\n[!] Results Summary:")
    print(f"    - Mean PSNR:  {mean_psnr:.4f}")
    print(f"    - Mean SSIM:  {mean_ssim:.4f}")
    print(f"    - Mean LPIPS: {mean_lpips:.4f}")
    print(f"    - Min PSNR:   {min_psnr:.4f} (Frame {worst_idx})")
    print(f"    - Max PSNR:   {max_psnr:.4f}")
    print(f"    - Saved to:   {args.output_json}")

if __name__ == "__main__":
    main()
