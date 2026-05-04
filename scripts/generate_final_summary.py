import csv
import json
import os

# Candidate metadata from sweep
sweep_summary_path = "/home/nygel/repos/RigGS/output/dnerf_jumpingjacks_fullres/stage2_node/forecasting/rotation_sweep_summary_80_20.csv"
output_summary_path = "/home/nygel/repos/RigGS/output/dnerf_jumpingjacks_fullres/stage2_node/forecasting/final_sweep_results_summary.csv"

candidates = []
with open(sweep_summary_path, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        candidates.append(row)

final_results = []

for i in range(5):
    cand = candidates[i]
    metrics_path = f"/home/nygel/repos/RigGS/output/dnerf_jumpingjacks_fullres/stage2_node/forecasting/metrics_renders_candidate_0{i}.json"
    
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            m = json.load(f)
            cand.update({
                "PSNR": m["mean_psnr"],
                "SSIM": m["mean_ssim"],
                "LPIPS": m["mean_lpips"],
                "min_PSNR": m["min_psnr"],
                "render_dir": f"/home/nygel/repos/RigGS/output/dnerf_jumpingjacks_fullres/stage2_node/forecasting/renders_sweep_candidate_0{i}"
            })
            final_results.append(cand)

if final_results:
    keys = final_results[0].keys()
    with open(output_summary_path, 'w', newline='') as f:
        dict_writer = csv.DictWriter(f, keys)
        dict_writer.writeheader()
        dict_writer.writerows(final_results)
    print(f"[!] Final summary saved to {output_summary_path}")
