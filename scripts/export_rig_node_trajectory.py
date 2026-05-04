import sys
import os
import torch
import numpy as np
import json
from argparse import ArgumentParser

# Add the project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene.skeleton_model import SkeletonModel
from utils.system_utils import searchForMaxIteration
from utils.time_utils import quaternion_to_matrix
from arguments import ModelParams, PipelineParams, OptimizationParams, get_combined_args

def main():
    parser = ArgumentParser(description="Export RigGS Stage 2 node trajectory as NPZ")
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    optimization_params = OptimizationParams(parser)
    
    # Custom exporter args
    parser.add_argument("--num_frames", type=int, default=200, help="Number of timestamps to sample")
    parser.add_argument("--output", type=str, default="rig_node_trajectory.npz", help="Output NPZ path")
    parser.add_argument("--iteration", type=int, default=-1, help="Checkpoint iteration (default: latest)")
    
    args = get_combined_args(parser)
    dataset = model_params.extract(args)
    opt = optimization_params.extract(args)

    # 1. Determine iteration
    if args.iteration == -1:
        iteration = searchForMaxIteration(os.path.join(dataset.model_path, "skeleton"))
        if iteration is None:
            print(f"Error: No skeleton checkpoints found in {dataset.model_path}/skeleton")
            return
    else:
        iteration = args.iteration

    print(f"[*] Target Iteration: {iteration}")

    # 2. Load static skeleton structure
    tree_path = os.path.join(dataset.model_path, "skeleton_tree.npz")
    if not os.path.exists(tree_path):
        print(f"Error: Required file {tree_path} not found.")
        return
    
    print(f"[*] Loading static skeleton from: {tree_path}")
    tree_data = np.load(tree_path, allow_pickle=True)
    nodes_rest_np = tree_data['nodes']
    nodes_rest = torch.from_numpy(nodes_rest_np).float().cuda()
    parents_np = tree_data['parents']
    parents = torch.from_numpy(parents_np).long().cuda()
    
    # Optional fields
    indices = tree_data.get('indices', None)
    template_idx = tree_data.get('template_idx', -1)

    num_nodes = nodes_rest.shape[0]
    print(f"[*] Skeleton has {num_nodes} joints.")
    
    # 3. Initialize SkeletonModel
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

    # 4. Load trained weights
    print(f"[*] Loading weights from: {dataset.model_path}")
    success = skeleton.load_weights(dataset.model_path, iteration=iteration)
    if not success:
        print(f"Error: Failed to load skeleton weights for iteration {iteration} in {dataset.model_path}")
        return
    
    # Ensure model is in eval mode
    skeleton.deform.eval()

    # 5. Export Node Trajectory
    timestamps = np.linspace(0.0, 1.0, args.num_frames)
    d_nodes_seq = []

    print(f"[*] Generating trajectory for {args.num_frames} frames...")
    
    with torch.no_grad():
        for i, t_val in enumerate(timestamps):
            t_tensor = torch.tensor(t_val).float().cuda()
            
            # get_pose_info queries the pose_net
            node_attrs = skeleton.deform.get_pose_info(t_tensor)
            
            local_rot = node_attrs['local_rotation'] # [K, 4]
            global_trans = node_attrs['global_trans'] # [3]
            
            # Compute posed joints using Forward Kinematics
            local_rot_matrix = quaternion_to_matrix(local_rot)
            posed_joints_origin, _ = skeleton.deform.chain_product_transform(local_rot_matrix, nodes_rest)
            
            # Apply global translation to the posed joints
            posed_joints = posed_joints_origin + global_trans
            
            d_nodes_seq.append(posed_joints.cpu().numpy())
            
            if (i + 1) % max(1, args.num_frames // 10) == 0:
                print(f"    Progress: {i+1}/{args.num_frames}")

    # 6. Prepare data for saving
    d_nodes_seq = np.stack(d_nodes_seq, axis=0) # [T, K, 3]
    delta_nodes_seq = d_nodes_seq - nodes_rest_np[None, :, :] # [T, K, 3]
    
    metadata = {
        "model_path": os.path.abspath(dataset.model_path),
        "iteration": int(iteration),
        "num_frames": int(args.num_frames),
        "num_nodes": int(num_nodes),
        "is_blender": bool(dataset.is_blender),
        "deform_type": dataset.deform_type,
        "shapes": {
            "nodes": list(nodes_rest_np.shape),
            "parents": list(parents_np.shape),
            "d_nodes": list(d_nodes_seq.shape),
            "delta_nodes": list(delta_nodes_seq.shape)
        }
    }

    save_dict = {
        "nodes": nodes_rest_np,
        "parents": parents_np,
        "d_nodes": d_nodes_seq,
        "delta_nodes": delta_nodes_seq,
        "timestamps": timestamps,
        "metadata_json": json.dumps(metadata, indent=2)
    }
    
    if indices is not None:
        save_dict["indices"] = indices
    if template_idx != -1:
        save_dict["template_idx"] = int(template_idx)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    np.savez(args.output, **save_dict)
    
    print(f"\n[!] Success: Exported to {args.output}")
    print(f"    - Nodes (Rest):   {nodes_rest_np.shape}")
    print(f"    - Parents:        {parents_np.shape}")
    print(f"    - d_nodes:        {d_nodes_seq.shape}    (T, K, 3)")
    print(f"    - delta_nodes:    {delta_nodes_seq.shape}    (T, K, 3)")

if __name__ == "__main__":
    main()
