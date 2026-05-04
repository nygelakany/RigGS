import sys
import os
import torch
import numpy as np
import json
from tqdm import tqdm
from argparse import ArgumentParser
import torchvision

# Add the project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene import Scene, GaussianModel
from scene.skeleton_model import SkeletonModel
from gaussian_renderer import render
from arguments import ModelParams, PipelineParams, OptimizationParams, get_combined_args
from utils.general_utils import safe_state

def main():
    parser = ArgumentParser(description="Render RigGS frames using forecasted node positions")
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    optimization_params = OptimizationParams(parser)
    
    # Custom renderer args
    parser.add_argument("--forecast_npz", type=str, required=True, help="Path to forecast results NPZ")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save renders")
    parser.add_argument("--iteration", type=int, default=-1, help="Checkpoint iteration (default: latest)")
    parser.add_argument("--test_run", action="store_true", help="Render only 2 frames for testing")
    
    args = get_combined_args(parser)
    dataset = model_params.extract(args)
    pipeline = pipeline_params.extract(args)
    opt = optimization_params.extract(args)
    
    safe_state(False)

    # 1. Load forecast data
    print(f"[*] Loading forecast data: {args.forecast_npz}")
    forecast_data = np.load(args.forecast_npz)
    pred_d_nodes = torch.from_numpy(forecast_data["pred_d_nodes"]).float().cuda()
    timestamps_future = forecast_data["timestamps_future"]
    parents = torch.from_numpy(forecast_data["parents"]).long().cuda()
    nodes_rest = torch.from_numpy(forecast_data["nodes"]).float().cuda()
    
    T_forecast = pred_d_nodes.shape[0]
    print(f"[*] Loaded {T_forecast} forecast frames.")

    # 2. Initialize Gaussian Model
    gs_fea_dim = dataset.hyper_dim
    gaussians = GaussianModel(dataset.sh_degree, fea_dim=gs_fea_dim, with_motion_mask=dataset.gs_with_motion_mask, use_isotropic_gs=dataset.use_isotropic_gs)
    
    # 3. Load Scene and Cameras
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False, use_pretrain_model=False)
    iteration = scene.loaded_iter
    
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # 4. Initialize Skeleton Model
    print("[*] Initializing SkeletonModel...")
    skeleton = SkeletonModel(
        joints=nodes_rest,
        parent_indices=parents,
        is_blender=dataset.is_blender,
        skinning=dataset.skinning,
        hyper_dim=dataset.hyper_dim,
        pred_opacity=dataset.pred_opacity,
        pred_color=dataset.pred_color,
        use_hash=dataset.use_hash,
        hash_time=dataset.hash_time,
        d_rot_as_res=dataset.d_rot_as_res,
        local_frame=dataset.local_frame,
        progressive_brand_time=dataset.progressive_brand_time,
        max_d_scale=dataset.max_d_scale,
        use_skinning_weight_mlp=dataset.use_skinning_weight_mlp,
        use_template_offsets=dataset.use_template_offsets,
        K=opt.skeleton_weight_knn
    )
    skeleton.load_weights(dataset.model_path, iteration=iteration)
    skeleton.deform.eval()

    # 5. Matching Cameras to Forecast Timestamps
    # The forecast corresponds to the end of the sequence.
    # We find cameras that match the timestamps in timestamps_future.
    all_cameras = sorted(scene.getTrainCameras() + scene.getTestCameras(), key=lambda x: x.fid)
    
    matched_views = []
    for t_val in timestamps_future:
        # Find camera with closest fid
        view = min(all_cameras, key=lambda x: abs(x.fid - t_val))
        matched_views.append(view)
        
    print(f"[*] Matched {len(matched_views)} views from the scene.")

    # 6. Render
    os.makedirs(args.output_dir, exist_ok=True)
    
    render_count = 2 if args.test_run else T_forecast
    
    print(f"[*] Starting rendering for {render_count} frames...")
    
    results_metadata = {
        "model_path": os.path.abspath(dataset.model_path),
        "forecast_npz": os.path.abspath(args.forecast_npz),
        "iteration": int(iteration),
        "num_rendered": render_count,
        "d_nodes_override": True,
        "frames": []
    }

    with torch.no_grad():
        for i in tqdm(range(render_count)):
            view = matched_views[i]
            view.load2device()
            
            fid = torch.tensor([view.fid]).float().cuda()
            time_input = skeleton.deform.expand_time(fid)
            
            # Inject pred_d_nodes
            curr_pred_d_nodes = pred_d_nodes[i]
            
            d_values = skeleton.step(
                gaussians.get_xyz.detach(), 
                time_input, 
                motion_mask=gaussians.motion_mask,
                override_d_nodes=curr_pred_d_nodes
            )
            
            d_xyz = d_values['d_xyz']
            d_rotation = d_values['d_rotation']
            d_scaling = d_values['d_scaling']
            d_opacity = d_values.get('d_opacity', None)
            d_color = d_values.get('d_color', None)
            
            # Render using the injected deformations
            render_pkg = render(
                view, 
                gaussians, 
                pipeline, 
                background, 
                d_xyz, 
                d_rotation, 
                d_scaling, 
                d_opacity=d_opacity, 
                d_color=d_color, 
                d_rot_as_res=dataset.d_rot_as_res
            )
            
            image = render_pkg["render"]
            
            # Save frame
            out_path = os.path.join(args.output_dir, f"frame_{i:04d}.png")
            torchvision.utils.save_image(image, out_path)
            
            results_metadata["frames"].append({
                "index": i,
                "timestamp": float(view.fid),
                "camera_uid": view.uid,
                "path": out_path
            })
            
            if i == 0:
                print(f"[*] First frame rendered. Size: {image.shape[1]}x{image.shape[2]}")

    # 7. Save metadata
    with open(os.path.join(args.output_dir, "render_metadata.json"), "w") as f:
        json.dump(results_metadata, f, indent=2)

    print(f"\n[!] Success: Renders saved in {args.output_dir}")

if __name__ == "__main__":
    main()
