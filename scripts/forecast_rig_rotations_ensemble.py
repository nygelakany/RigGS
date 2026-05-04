import os
import sys
import numpy as np
import json
from tqdm import tqdm
from argparse import ArgumentParser
import itertools

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import utilities from existing scripts
from scripts.forecast_rig_rotations_cyclic_residual import (
    quat_to_log, log_to_quat, enforce_quat_continuity, 
    chain_product_transform_np, quat_to_mat_np,
    hankel_dmd_forecast, simple_forecast
)

def get_forecasts(log_rot_flat, global_trans, T_obs, T_total, nodes_rest, parents):
    """
    Generate candidates for a given observation window.
    Returns: {method_name: (pred_log_rot, pred_trans)}
    """
    K = len(parents)
    results = {}
    
    # 1. Absolute Hankel (Candidate 00: Delay 30, Rank auto)
    h_log, _ = hankel_dmd_forecast(log_rot_flat[:T_obs], T_total, delay=min(T_obs//2, 30), rank='auto')
    h_trans, _ = hankel_dmd_forecast(global_trans[:T_obs], T_total, delay=min(T_obs//2, 30), rank='auto')
    if h_log is not None and h_trans is not None:
        results['hankel'] = (h_log.reshape(T_total, K, 3), h_trans)
        
    # 2. Cyclic Residual (W=20, res=hankel, trans=constant_velocity)
    W = 20
    target_context = log_rot_flat[T_obs - W : T_obs]
    best_err = float('inf'); best_s = -1
    # Ensure source segment has enough space for context and future
    for s in range(T_obs - W - (T_total - T_obs)):
        candidate_context = log_rot_flat[s : s + W]
        err = np.mean((target_context - candidate_context)**2)
        if err < best_err: best_err = err; best_s = s
    
    if best_s != -1:
        prior_full = log_rot_flat[best_s : best_s + W + (T_total - T_obs)]
        prior_context = prior_full[:W]; prior_future = prior_full[W:]
        obs_context = log_rot_flat[T_obs-W : T_obs]
        obs_res = obs_context - prior_context
        # Hankel residual
        res_ext, _ = hankel_dmd_forecast(obs_res, W + (T_total - T_obs), delay=min(W//2, 10), rank='auto')
        if res_ext is not None:
            pred_log_fut = prior_future + res_ext[W:]
            # Const vel trans
            trans_ext = simple_forecast(global_trans[:T_obs], T_total, 'constant_velocity')
            full_log = np.concatenate([log_rot_flat[:T_obs], pred_log_fut], axis=0).reshape(T_total, K, 3)
            results['cyclic'] = (full_log, trans_ext)

    # 3. Constant Velocity
    cv_log = simple_forecast(log_rot_flat[:T_obs], T_total, 'constant_velocity')
    cv_trans = simple_forecast(global_trans[:T_obs], T_total, 'constant_velocity')
    results['constant_velocity'] = (cv_log.reshape(T_total, K, 3), cv_trans)

    # 4. Linear
    lin_log = simple_forecast(log_rot_flat[:T_obs], T_total, 'linear')
    lin_trans = simple_forecast(global_trans[:T_obs], T_total, 'linear')
    results['linear'] = (lin_log.reshape(T_total, K, 3), lin_trans)
    
    return results

def main():
    parser = ArgumentParser()
    parser.add_argument("--input_npz", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--metrics_output", type=str, required=True)
    args = parser.parse_args()

    data_npz = np.load(args.input_npz)
    local_rot = data_npz["local_rotation"]
    global_trans = data_npz["global_trans"]
    nodes_rest = data_npz["nodes"]
    parents = data_npz["parents"]
    d_nodes = data_npz["d_nodes"]
    
    T_total, K, _ = local_rot.shape
    num_observed = 160
    T_future = 40
    
    # Pre-process
    local_rot_cont = enforce_quat_continuity(local_rot)
    log_rot = quat_to_log(local_rot_cont)
    log_rot_flat = log_rot.reshape(T_total, -1)
    
    # 1. Validation Split (0-129 context, 130-159 validation)
    T_train = 130
    T_val = 160
    print("[*] Generating validation forecasts...")
    val_candidates = get_forecasts(log_rot_flat, global_trans, T_train, T_val, nodes_rest, parents)
    
    # 2. Weight Sweep
    methods = sorted(val_candidates.keys())
    num_m = len(methods)
    print(f"[*] Validating ensemble of: {methods}")
    
    best_val_err = float('inf')
    best_weights = None
    
    # Generate weight grid (step 0.1, sums to 1)
    weight_options = [np.round(x, 1) for x in np.arange(0, 1.1, 0.1)]
    combinations = [c for c in itertools.product(weight_options, repeat=num_m) if np.isclose(sum(c), 1.0)]
    
    val_gt_nodes = d_nodes[T_train:T_val]
    
    for weights in tqdm(combinations, desc="Weight Sweep"):
        # Combine val forecasts
        ens_log = np.zeros((T_val, K, 3))
        ens_trans = np.zeros((T_val, 3))
        for w, m in zip(weights, methods):
            if w == 0: continue
            ens_log += w * val_candidates[m][0]
            ens_trans += w * val_candidates[m][1]
        
        # Eval on validation window
        errs = []
        for t in range(T_train, T_val):
            p_quat = log_to_quat(ens_log[t])
            p_mat = quat_to_mat_np(p_quat)
            p_nodes = chain_product_transform_np(p_mat, nodes_rest, parents) + ens_trans[t]
            errs.append(np.mean(np.linalg.norm(p_nodes - val_gt_nodes[t - T_train], axis=-1)))
        
        mean_err = np.mean(errs)
        if mean_err < best_val_err:
            best_val_err = mean_err
            best_weights = weights

    print(f"[*] Best Validation Error: {best_val_err:.6f}")
    weight_dict = dict(zip(methods, best_weights))
    print(f"[*] Optimal Weights: {weight_dict}")
    
    # 3. Final Forecast (0-159 context, 160-199 future)
    print("[*] Generating final candidate forecasts...")
    final_candidates = get_forecasts(log_rot_flat, global_trans, num_observed, T_total, nodes_rest, parents)
    
    ens_log_final = np.zeros((T_total, K, 3))
    ens_trans_final = np.zeros((T_total, 3))
    for w, m in zip(best_weights, methods):
        if w == 0: continue
        ens_log_final += w * final_candidates[m][0]
        ens_trans_final += w * final_candidates[m][1]
        
    pred_quat_future = log_to_quat(ens_log_final[num_observed:].reshape(T_future, K, 3))
    pred_trans_future = ens_trans_final[num_observed:]
    
    # Save
    save_dict = {
        "pred_local_rotation": pred_quat_future,
        "gt_local_rotation": local_rot[num_observed:],
        "pred_global_trans": pred_trans_future,
        "gt_global_trans": global_trans[num_observed:],
        "nodes": nodes_rest,
        "parents": parents,
        "timestamps_future": data_npz["timestamps"][num_observed:],
        "metadata_json": json.dumps({
            "weights": {m: float(w) for m, w in weight_dict.items()},
            "val_err": float(best_val_err)
        })
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    np.savez(args.output, **save_dict)
    
    # Future Node Metrics
    gt_future_nodes = d_nodes[num_observed:]
    future_errs = []
    for i in range(T_future):
        p_quat = pred_quat_future[i]
        p_mat = quat_to_mat_np(p_quat)
        p_nodes = chain_product_transform_np(p_mat, nodes_rest, parents) + pred_trans_future[i]
        future_errs.append(np.mean(np.linalg.norm(p_nodes - gt_future_nodes[i], axis=-1)))
    
    metrics = {
        "mean_node_error": float(np.mean(future_errs)),
        "weights": {m: float(w) for m, w in weight_dict.items()},
        "val_score": float(best_val_err)
    }
    with open(args.metrics_output, "w") as f:
        json.dump(metrics, f, indent=2)
        
    print(f"\n[!] Success: {args.output}")
    print(f"[*] Future Mean Node Error: {metrics['mean_node_error']:.6f}")

if __name__ == "__main__":
    main()
