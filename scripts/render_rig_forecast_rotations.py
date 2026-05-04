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
    parser = ArgumentParser(description="Render RigGS frames using forecasted joint rotations")
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    optimization_params = OptimizationParams(parser)
    
    # Custom renderer args
    parser.add_argument("--forecast_npz", type=str, required=True, help="Path to forecast results NPZ")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save renders")
    parser.add_argument("--iteration", type=int, default=-1, help="Checkpoint iteration (default: latest)")
    
    args = get_combined_args(parser)
    dataset = model_params.extract(args)
    pipeline = pipeline_params.extract(args)
    opt = optimization_params.extract(args)
    
    safe_state(False)

    # 1. Load forecast data
    print(f"[*] Loading forecast data: {args.forecast_npz}")
    forecast_data = np.load(args.forecast_npz)
    pred_local_rotation = torch.from_numpy(forecast_data["pred_local_rotation"]).float().cuda()
    pred_global_trans = torch.from_numpy(forecast_data["pred_global_trans"]).float().cuda()
    timestamps_future = forecast_data["timestamps_future"]
    parents = torch.from_numpy(forecast_data["parents"]).long().cuda()
    nodes_rest = torch.from_numpy(forecast_data["nodes"]).float().cuda()
    
    T_forecast = pred_local_rotation.shape[0]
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

    # 5. Matching Cameras
    all_cameras = sorted(scene.getTrainCameras() + scene.getTestCameras(), key=lambda x: x.fid)
    matched_views = []
    for t_val in timestamps_future:
        view = min(all_cameras, key=lambda x: abs(x.fid - t_val))
        matched_views.append(view)
        
    print(f"[*] Matched {len(matched_views)} views.")

    # 6. Render
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"[*] Starting rendering for {T_forecast} frames...")
    
    results_metadata = {
        "model_path": os.path.abspath(dataset.model_path),
        "forecast_npz": os.path.abspath(args.forecast_npz),
        "iteration": int(iteration),
        "num_rendered": T_forecast,
        "pose_override": "local_rotation+global_trans"
    }

    with torch.no_grad():
        for i in tqdm(range(T_forecast)):
            view = matched_views[i]
            view.load2device()
            
            fid = torch.tensor([view.fid]).float().cuda()
            # We still need time_input for template offsets if they are enabled,
            # but the actual skeleton pose will be overridden.
            time_input = skeleton.deform.expand_time(fid)
            
            # Inject predicted rotations and translations
            curr_rot = pred_local_rotation[i]
            curr_trans = pred_global_trans[i]
            
            # skeleton.step calls skeleton.deform.forward
            d_values = skeleton.step(
                gaussians.get_xyz.detach(), 
                time_input, 
                motion_mask=gaussians.motion_mask,
                override_local_rotation=curr_rot,
                override_global_trans=curr_trans
            )
            
            render_pkg = render(
                view, 
                gaussians, 
                pipeline, 
                background, 
                d_values['d_xyz'], 
                d_values['d_rotation'], 
                d_values['d_scaling'], 
                d_opacity=d_values.get('d_opacity', None), 
                d_color=d_values.get('d_color', None), 
                d_rot_as_res=dataset.d_rot_as_res
            )
            
            out_path = os.path.join(args.output_dir, f"frame_{i:04d}.png")
            torchvision.utils.save_image(render_pkg["render"], out_path)

    with open(os.path.join(args.output_dir, "render_metadata.json"), "w") as f:
        json.dump(results_metadata, f, indent=2)

    print(f"\n[!] Success: Renders saved in {args.output_dir}")

if __name__ == "__main__":
    main()
