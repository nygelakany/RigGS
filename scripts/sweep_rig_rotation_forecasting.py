import os
import sys
import numpy as np
import json
import csv
from tqdm import tqdm
from argparse import ArgumentParser
import itertools

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def hankel_dmd_forecast(data, T_total, delay=20, rank='auto', damping=1.0):
    """
    data: [num_observed, D]
    """
    m, D = data.shape
    num_observed = m
    T = T_total
    
    d = delay
    num_cols = m - d + 1
    
    if num_cols <= 1:
        return None, None

    H = np.zeros((d * D, num_cols))
    for i in range(d):
        H[i*D : (i+1)*D, :] = data[i : i + num_cols].T
    
    X = H[:, :-1]
    Y = H[:, 1:]
    
    try:
        U, S, Vh = np.linalg.svd(X, full_matrices=False)
    except np.linalg.LinAlgError:
        return None, None
    
    if rank == 'auto':
        energy = np.cumsum(S**2) / np.sum(S**2)
        r = np.argmax(energy > 0.999) + 1
        r = min(r, X.shape[1] - 1)
    else:
        r = int(rank)
        r = min(r, X.shape[1] - 1)
        
    U_r = U[:, :r]
    S_r = np.diag(S[:r])
    V_r = Vh[:r, :].T.conj()
    
    # A_tilde = U_r.T @ Y @ V_r @ np.linalg.inv(S_r)
    A_tilde = U_r.T @ Y @ V_r @ np.linalg.inv(S_r)
    
    try:
        eigvals, eigvecs = np.linalg.eig(A_tilde)
    except np.linalg.LinAlgError:
        return None, None

    Phi = Y @ V_r @ np.linalg.inv(S_r) @ eigvecs
    b = np.linalg.lstsq(Phi, H[:, 0], rcond=None)[0]
    
    forecast_H = []
    for t in range(T):
        # Apply damping to eigenvalues for stabilization
        h_t = Phi @ ((eigvals * damping)**t * b)
        forecast_H.append(h_t.real)
    
    forecast_H = np.array(forecast_H)
    pred_data = forecast_H[:, :D]
    
    return pred_data, r

def simple_forecast(data, T_total, method='constant_velocity'):
    m, D = data.shape
    T_future = T_total - m
    
    if method == 'constant_velocity':
        v = data[-1] - data[-2] if m > 1 else np.zeros(D)
        future = [data[-1] + v * i for i in range(1, T_future + 1)]
        return np.concatenate([data, np.array(future)], axis=0)
    elif method == 'linear':
        x = np.arange(m)
        future_x = np.arange(m, T_total)
        preds = []
        for d in range(D):
            p = np.polyfit(x, data[:, d], 1)
            preds.append(np.polyval(p, np.concatenate([x, future_x])))
        return np.stack(preds, axis=1)
    elif method == 'polynomial2':
        x = np.arange(m)
        future_x = np.arange(m, T_total)
        preds = []
        for d in range(D):
            p = np.polyfit(x, data[:, d], 2)
            preds.append(np.polyval(p, np.concatenate([x, future_x])))
        return np.stack(preds, axis=1)
    return data

def quat_to_log(q):
    w = np.clip(q[..., 0], -1.0, 1.0)
    v = q[..., 1:]
    theta = 2 * np.arccos(w)
    sin_half_theta = np.sqrt(np.clip(1.0 - w*w, 0.0, 1.0))
    mask = sin_half_theta > 1e-6
    log_v = np.zeros_like(v)
    log_v[mask] = v[mask] / sin_half_theta[mask, None] * theta[mask, None]
    return log_v

def log_to_quat(l):
    theta = np.linalg.norm(l, axis=-1, keepdims=True)
    mask = theta[..., 0] > 1e-6
    v = np.zeros_like(l)
    v[mask] = l[mask] / theta[mask] * np.sin(theta[mask] / 2)
    w = np.cos(theta / 2)
    q = np.concatenate([w, v], axis=-1)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return q

def enforce_quat_continuity(q):
    T, K, _ = q.shape
    q_cont = np.copy(q)
    for t in range(1, T):
        dot = np.sum(q_cont[t] * q_cont[t-1], axis=-1, keepdims=True)
        q_cont[t] = np.where(dot < 0, -q_cont[t], q_cont[t])
    return q_cont

def moving_average(data, window=3):
    if window <= 1: return data
    pad = window // 2
    padded = np.pad(data, ((pad, pad), (0, 0)), mode='edge')
    return np.array([np.mean(padded[i:i+window], axis=0) for i in range(len(data))])

def chain_product_transform_np(rot_mats, nodes_rest, parents):
    """
    Pure numpy FK implementation
    rot_mats: [K, 3, 3]
    nodes_rest: [K, 3]
    parents: [K]
    """
    K = len(parents)
    joints = nodes_rest[:, :, None]
    
    virtual_parents = np.copy(parents)
    virtual_parents[0] = 0 # root
    
    RJ = rot_mats @ joints[virtual_parents]
    local_trans = joints[virtual_parents] - RJ
    
    # 4x4 transforms
    transforms_mat = np.zeros((K, 4, 4))
    transforms_mat[:, :3, :3] = rot_mats
    transforms_mat[:, :3, 3:4] = local_trans
    transforms_mat[:, 3, 3] = 1.0
    
    transform_chain = [transforms_mat[0]]
    for i in range(1, K):
        curr_res = transform_chain[parents[i]] @ transforms_mat[i]
        transform_chain.append(curr_res)
    
    global_transforms = np.stack(transform_chain, axis=0)
    joints_homogen = np.pad(nodes_rest, ((0,0), (0,1)), constant_values=1)[..., None]
    posed_joints = (global_transforms @ joints_homogen).squeeze()[:, :3]
    
    return posed_joints

def quat_to_mat_np(q):
    # w, x, y, z
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    N = q.shape[0]
    mat = np.zeros((N, 3, 3))
    mat[:, 0, 0] = 1 - 2*y**2 - 2*z**2
    mat[:, 0, 1] = 2*x*y - 2*z*w
    mat[:, 0, 2] = 2*x*z + 2*y*w
    mat[:, 1, 0] = 2*x*y + 2*z*w
    mat[:, 1, 1] = 1 - 2*x**2 - 2*z**2
    mat[:, 1, 2] = 2*y*z - 2*x*w
    mat[:, 2, 0] = 2*x*z - 2*y*w
    mat[:, 2, 1] = 2*y*z + 2*x*w
    mat[:, 2, 2] = 1 - 2*x**2 - 2*y**2
    return mat

def main():
    parser = ArgumentParser()
    parser.add_argument("--input_npz", type=str, required=True)
    parser.add_argument("--observed_ratio", type=float, default=0.8)
    parser.add_argument("--output_csv", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    data_npz = np.load(args.input_npz)
    local_rot = data_npz["local_rotation"] # [200, K, 4]
    global_trans = data_npz["global_trans"] # [200, 3]
    nodes_rest = data_npz["nodes"]
    parents = data_npz["parents"]
    
    T_total, K, _ = local_rot.shape
    num_observed = int(T_total * args.observed_ratio) # 160
    
    # Internal validation split
    T_train = 130
    T_val = 160
    
    # Pre-process rotations
    local_rot_cont = enforce_quat_continuity(local_rot)
    log_rot = quat_to_log(local_rot_cont) # [200, K, 3]
    
    # Search space
    delays = [10, 20, 30, 40]
    ranks = [10, 20, 30, 'auto']
    representations = ['absolute', 'residual']
    trans_methods = ['hankel', 'constant_velocity', 'polynomial2']
    smoothings = [None, 3]
    dampings = [1.0, 0.99, 0.98]
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    results = []
    
    configs = list(itertools.product(delays, ranks, representations, trans_methods, smoothings, dampings))
    print(f"[*] Total configs to test: {len(configs)}")
    
    for config in tqdm(configs):
        delay, rank, rep, t_method, smooth, damp = config
        
        # 1. Validation Run
        # Fit on 0:T_train, validate on T_train:T_val
        val_obs_log = log_rot[:T_train]
        if rep == 'residual':
            val_obs_log = val_obs_log - val_obs_log[-1:]
            
        val_obs_log_flat = val_obs_log.reshape(T_train, -1)
        pred_log_flat, r_used = hankel_dmd_forecast(val_obs_log_flat, T_val, delay=delay, rank=rank, damping=damp)
        
        if pred_log_flat is None: continue
        
        pred_log = pred_log_flat.reshape(T_val, K, 3)
        if rep == 'residual':
            pred_log = pred_log + log_rot[T_train-1]
            
        # Global trans val
        val_obs_trans = global_trans[:T_train]
        if t_method == 'hankel':
            pred_trans, _ = hankel_dmd_forecast(val_obs_trans, T_val, delay=delay, rank=rank, damping=damp)
        else:
            pred_trans = simple_forecast(val_obs_trans, T_val, method=t_method)
            
        if pred_trans is None: continue
        
        # Reconstruct for val frames
        val_frames = np.arange(T_train, T_val)
        val_gt_nodes = data_npz["d_nodes"][val_frames]
        
        val_errs = []
        for i, t in enumerate(val_frames):
            p_log = pred_log[t]
            if smooth:
                # Basic smoothing for validation (just local)
                pass 
            p_quat = log_to_quat(p_log)
            p_mat = quat_to_mat_np(p_quat)
            p_nodes = chain_product_transform_np(p_mat, nodes_rest, parents) + pred_trans[t]
            val_errs.append(np.mean(np.linalg.norm(p_nodes - val_gt_nodes[i], axis=-1)))
        
        val_score = np.mean(val_errs)
        
        results.append({
            "delay": delay, "rank": rank, "rep": rep, "t_method": t_method, 
            "smooth": smooth, "damp": damp, "val_score": val_score, "rank_used": r_used
        })

    # Sort and take top 10
    results.sort(key=lambda x: x["val_score"])
    top_10 = results[:10]
    
    # 2. Final Forecast for top candidates
    final_results = []
    for i, res in enumerate(top_10):
        delay, rank, rep, t_method, smooth, damp = res["delay"], res["rank"], res["rep"], res["t_method"], res["smooth"], res["damp"]
        
        obs_log = log_rot[:num_observed]
        if rep == 'residual':
            obs_log = obs_log - obs_log[-1:]
        
        obs_log_flat = obs_log.reshape(num_observed, -1)
        pred_log_flat, r_used = hankel_dmd_forecast(obs_log_flat, T_total, delay=delay, rank=rank, damping=damp)
        
        pred_log = pred_log_flat.reshape(T_total, K, 3)
        if rep == 'residual':
            pred_log = pred_log + log_rot[num_observed-1]
            
        if smooth:
            pred_log = moving_average(pred_log.reshape(T_total, -1), window=smooth).reshape(T_total, K, 3)
            
        obs_trans = global_trans[:num_observed]
        if t_method == 'hankel':
            pred_trans, _ = hankel_dmd_forecast(obs_trans, T_total, delay=delay, rank=rank, damping=damp)
        else:
            pred_trans = simple_forecast(obs_trans, T_total, method=t_method)
            
        pred_quat = log_to_quat(pred_log)
        
        future_indices = np.arange(num_observed, T_total)
        pred_quat_future = pred_quat[future_indices]
        gt_quat_future = local_rot[future_indices]
        
        dot = np.abs(np.sum(pred_quat_future * gt_quat_future, axis=-1))
        angular_err = np.mean(2 * np.arccos(np.clip(dot, 0, 1)) * 180 / np.pi)
        
        # Reconstruct nodes for future metrics
        future_gt_nodes = data_npz["d_nodes"][future_indices]
        future_node_errs = []
        for j, t in enumerate(future_indices):
            p_quat = pred_quat[t]
            p_mat = quat_to_mat_np(p_quat)
            p_nodes = chain_product_transform_np(p_mat, nodes_rest, parents) + pred_trans[t]
            future_node_errs.append(np.mean(np.linalg.norm(p_nodes - future_gt_nodes[j], axis=-1)))
        future_node_err = np.mean(future_node_errs)

        out_path = os.path.join(args.output_dir, f"candidate_{i:02d}.npz")
        np.savez(out_path, 
                 pred_local_rotation=pred_quat_future,
                 pred_global_trans=pred_trans[future_indices],
                 nodes=nodes_rest, parents=parents, timestamps_future=data_npz["timestamps"][future_indices])
        
        final_results.append({
            "candidate_id": i, "delay": delay, "rank": rank, "representation": rep,
            "global_translation_method": t_method, "smoothing": smooth, "damping": damp,
            "validation_score": res["val_score"], "future_rotation_error": angular_err,
            "future_node_error": future_node_err, "forecast_npz": out_path
        })

    # Save summary
    keys = final_results[0].keys()
    with open(args.output_csv, 'w', newline='') as f:
        dict_writer = csv.DictWriter(f, keys)
        dict_writer.writeheader()
        dict_writer.writerows(final_results)
        
    print(f"\n[!] Sweep complete. Top candidate validation score: {top_10[0]['val_score']:.6f}")
    print(f"[*] Top candidate future node error: {final_results[0]['future_node_error']:.6f}")

if __name__ == "__main__":
    main()
