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
    parser = ArgumentParser(description="Render RigGS frames using ORACLE ground-truth joint rotations")
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    optimization_params = OptimizationParams(parser)
    
    # Oracle args
    parser.add_argument("--rotation_npz", type=str, required=True, help="Path to exported rig_rotation_sequence.npz")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save oracle renders")
    parser.add_argument("--future_start", type=int, default=160, help="Start index of oracle window")
    parser.add_argument("--future_count", type=int, default=40, help="Number of frames to render")
    parser.add_argument("--iteration", type=int, default=-1, help="Checkpoint iteration")
    
    args = get_combined_args(parser)
    dataset = model_params.extract(args)
    pipeline = pipeline_params.extract(args)
    opt = optimization_params.extract(args)
    
    safe_state(False)

    # 1. Load Oracle GT data
    print(f"[*] Loading Oracle GT data: {args.rotation_npz}")
    data = np.load(args.rotation_npz)
    
    gt_local_rotation = torch.from_numpy(data["local_rotation"]).float().cuda()
    gt_global_trans = torch.from_numpy(data["global_trans"]).float().cuda()
    all_timestamps = data["timestamps"]
    parents = torch.from_numpy(data["parents"]).long().cuda()
    nodes_rest = torch.from_numpy(data["nodes"]).float().cuda()
    
    # Slice the oracle window
    slice_indices = np.arange(args.future_start, args.future_start + args.future_count)
    oracle_rotations = gt_local_rotation[slice_indices]
    oracle_trans = gt_global_trans[slice_indices]
    oracle_timestamps = all_timestamps[slice_indices]
    
    print(f"[*] Rendering Oracle window: {args.future_start} to {args.future_start + args.future_count - 1}")

    # 2. Initialize Gaussian Model
    gaussians = GaussianModel(dataset.sh_degree, fea_dim=dataset.hyper_dim, with_motion_mask=dataset.gs_with_motion_mask, use_isotropic_gs=dataset.use_isotropic_gs)
    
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
    for t_val in oracle_timestamps:
        view = min(all_cameras, key=lambda x: abs(x.fid - t_val))
        matched_views.append(view)

    # 6. Render
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"[*] Starting Oracle rendering for {args.future_count} frames...")
    
    results_metadata = {
        "model_path": os.path.abspath(dataset.model_path),
        "oracle_source": os.path.abspath(args.rotation_npz),
        "iteration": int(iteration),
        "num_rendered": args.future_count,
        "oracle": True
    }

    with torch.no_grad():
        for i in tqdm(range(args.future_count)):
            view = matched_views[i]
            view.load2device()
            
            fid = torch.tensor([view.fid]).float().cuda()
            time_input = skeleton.deform.expand_time(fid)
            
            # Inject ORACLE ground-truth
            curr_rot = oracle_rotations[i]
            curr_trans = oracle_trans[i]
            
            d_values = skeleton.step(
                gaussians.get_xyz.detach(), 
                time_input, 
                motion_mask=gaussians.motion_mask,
                override_local_rotation=curr_rot,
                override_global_trans=curr_trans
            )
            
            render_pkg = render(
                view, gaussians, pipeline, background, 
                d_values['d_xyz'], d_values['d_rotation'], d_values['d_scaling'], 
                d_opacity=d_values.get('d_opacity', None), 
                d_color=d_values.get('d_color', None), 
                d_rot_as_res=dataset.d_rot_as_res
            )
            
            out_path = os.path.join(args.output_dir, f"frame_{i:04d}.png")
            torchvision.utils.save_image(render_pkg["render"], out_path)

    with open(os.path.join(args.output_dir, "render_metadata.json"), "w") as f:
        json.dump(results_metadata, f, indent=2)

    print(f"\n[!] Success: Oracle renders saved in {args.output_dir}")

if __name__ == "__main__":
    main()
