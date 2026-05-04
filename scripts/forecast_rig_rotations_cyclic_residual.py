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

def quat_to_log(q):
    # q: [..., 4] (w, x, y, z)
    w = np.clip(q[..., 0], -1.0, 1.0)
    v = q[..., 1:]
    theta = 2 * np.arccos(w)
    sin_half_theta = np.sqrt(np.clip(1.0 - w*w, 0.0, 1.0))
    mask = sin_half_theta > 1e-6
    log_v = np.zeros_like(v)
    log_v[mask] = v[mask] / sin_half_theta[mask, None] * theta[mask, None]
    return log_v

def log_to_quat(l):
    # l: [..., 3]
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

def chain_product_transform_np(rot_mats, nodes_rest, parents):
    K = len(parents)
    joints = nodes_rest[:, :, None]
    virtual_parents = np.copy(parents)
    virtual_parents[0] = 0
    RJ = rot_mats @ joints[virtual_parents]
    local_trans = joints[virtual_parents] - RJ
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

def hankel_dmd_forecast(data, T_total, delay=20, rank='auto', damping=1.0):
    m, D = data.shape
    T = T_total
    d = delay
    num_cols = m - d + 1
    if num_cols <= 1: return None, None
    H = np.zeros((d * D, num_cols))
    for i in range(d):
        H[i*D : (i+1)*D, :] = data[i : i + num_cols].T
    X = H[:, :-1]
    Y = H[:, 1:]
    try:
        U, S, Vh = np.linalg.svd(X, full_matrices=False)
    except: return None, None
    if rank == 'auto':
        energy = np.cumsum(S**2) / np.sum(S**2)
        r = np.argmax(energy > 0.999) + 1
        r = min(r, X.shape[1] - 1)
    else:
        r = min(int(rank), X.shape[1] - 1)
    U_r = U[:, :r]; S_r = np.diag(S[:r]); V_r = Vh[:r, :].T.conj()
    A_tilde = U_r.T @ Y @ V_r @ np.linalg.inv(S_r)
    try:
        eigvals, eigvecs = np.linalg.eig(A_tilde)
    except: return None, None
    Phi = Y @ V_r @ np.linalg.inv(S_r) @ eigvecs
    b = np.linalg.lstsq(Phi, H[:, 0], rcond=None)[0]
    forecast_H = []
    for t in range(T):
        h_t = Phi @ ((eigvals * damping)**t * b)
        forecast_H.append(h_t.real)
    forecast_H = np.array(forecast_H)
    return forecast_H[:, :D], r

def simple_forecast(data, T_total, method='constant_velocity'):
    m, D = data.shape
    T_future = T_total - m
    if method == 'constant_velocity':
        v = data[-1] - data[-2] if m > 1 else np.zeros(D)
        future = [data[-1] + v * i for i in range(1, T_future + 1)]
        return np.concatenate([data, np.array(future)], axis=0)
    elif method == 'linear':
        x = np.arange(m); future_x = np.arange(m, T_total); preds = []
        for d in range(D):
            p = np.polyfit(x, data[:, d], 1)
            preds.append(np.polyval(p, np.concatenate([x, future_x])))
        return np.stack(preds, axis=1)
    elif method == 'polynomial2':
        x = np.arange(m); future_x = np.arange(m, T_total); preds = []
        for d in range(D):
            p = np.polyfit(x, data[:, d], 2)
            preds.append(np.polyval(p, np.concatenate([x, future_x])))
        return np.stack(preds, axis=1)
    return data

def find_cyclic_prior(data, nodes_data, parents, T_obs, T_future, W):
    roots = np.where(parents == -1)[0]
    root_idx = roots[0] if len(roots) > 0 else 0
    rel_nodes = nodes_data - nodes_data[:, root_idx : root_idx + 1, :]
    rel_nodes_flat = rel_nodes.reshape(len(nodes_data), -1)
    target_context = rel_nodes_flat[T_obs - W : T_obs]
    best_err = float('inf')
    best_s = -1
    for s in range(T_obs - W - T_future):
        candidate_context = rel_nodes_flat[s : s + W]
        err = np.mean((target_context - candidate_context)**2)
        if err < best_err:
            best_err = err
            best_s = s
    if best_s == -1: return None, None
    prior_full = data[best_s : best_s + W + T_future]
    return prior_full, best_s

def main():
    parser = ArgumentParser()
    parser.add_argument("--input_npz", type=str, required=True)
    parser.add_argument("--observed_ratio", type=float, default=0.8)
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
    num_observed = int(T_total * args.observed_ratio)
    T_future = T_total - num_observed
    
    local_rot_cont = enforce_quat_continuity(local_rot)
    log_rot = quat_to_log(local_rot_cont)
    log_rot_flat = log_rot.reshape(T_total, -1)
    
    T_train = 130
    T_val_future = 160 - T_train
    
    W_options = [10, 20, 30, 40]
    res_methods = ['zero', 'constant', 'hankel']
    trans_methods = ['cyclic', 'constant_velocity', 'hankel']
    alphas = [0.0, 0.5, 1.0]
    
    best_val_score = float('inf')
    best_config = None
    
    print("[*] Running internal validation...")
    configs = list(itertools.product(W_options, res_methods, trans_methods, alphas))
    for W, res_m, t_m, alpha in tqdm(configs):
        val_obs_log = log_rot_flat[:T_train]
        val_obs_trans = global_trans[:T_train]
        val_nodes = d_nodes[:T_train]
        
        prior_full, s_start = find_cyclic_prior(val_obs_log, val_nodes, parents, T_train, T_val_future, W)
        if prior_full is None: continue
        
        prior_context = prior_full[:W]
        prior_future = prior_full[W:]
        
        obs_context = val_obs_log[T_train-W : T_train]
        obs_res = obs_context - prior_context
        
        if res_m == 'zero':
            pred_res_future = np.zeros((T_val_future, K*3))
        elif res_m == 'constant':
            pred_res_future = np.tile(obs_res[-1:], (T_val_future, 1))
        elif res_m == 'hankel':
            pred_res_ext, _ = hankel_dmd_forecast(obs_res, W + T_val_future, delay=min(W//2, 5), rank='auto')
            if pred_res_ext is None: continue
            pred_res_future = pred_res_ext[W:]
        
        pred_log_future = prior_future + alpha * pred_res_future
        
        if t_m == 'cyclic':
            trans_prior_full = val_obs_trans[s_start : s_start + W + T_val_future]
            pred_trans_future = trans_prior_full[W:]
        elif t_m == 'constant_velocity':
            trans_ext = simple_forecast(val_obs_trans, T_train + T_val_future, 'constant_velocity')
            pred_trans_future = trans_ext[T_train:]
        elif t_m == 'hankel':
            trans_ext, _ = hankel_dmd_forecast(val_obs_trans, T_train + T_val_future, delay=min(T_train//2, 20), rank='auto')
            if trans_ext is None: continue
            pred_trans_future = trans_ext[T_train:]
            
        val_gt_nodes = d_nodes[T_train : T_train + T_val_future]
        val_errs = []
        for i in range(T_val_future):
            p_quat = log_to_quat(pred_log_future[i].reshape(K, 3))
            p_mat = quat_to_mat_np(p_quat)
            p_nodes = chain_product_transform_np(p_mat, nodes_rest, parents) + pred_trans_future[i]
            val_errs.append(np.mean(np.linalg.norm(p_nodes - val_gt_nodes[i], axis=-1)))
        
        score = np.mean(val_errs)
        if score < best_val_score:
            best_val_score = score
            best_config = (W, res_m, t_m, alpha)

    print(f"[*] Best Validation Score: {best_val_score:.6f}")
    print(f"[*] Best Config: W={best_config[0]}, res={best_config[1]}, trans={best_config[2]}, alpha={best_config[3]}")
    
    W, res_m, t_m, alpha = best_config
    obs_log = log_rot_flat[:num_observed]
    obs_trans = global_trans[:num_observed]
    obs_nodes = d_nodes[:num_observed]
    
    prior_full, s_start = find_cyclic_prior(obs_log, obs_nodes, parents, num_observed, T_future, W)
    prior_context = prior_full[:W]
    prior_future = prior_full[W:]
    
    obs_context = obs_log[num_observed-W : num_observed]
    obs_res = obs_context - prior_context
    
    if res_m == 'zero':
        pred_res_future = np.zeros((T_future, K*3))
    elif res_m == 'constant':
        pred_res_future = np.tile(obs_res[-1:], (T_future, 1))
    elif res_m == 'hankel':
        pred_res_ext, _ = hankel_dmd_forecast(obs_res, W + T_future, delay=min(W//2, 10), rank='auto')
        pred_res_future = pred_res_ext[W:]
        
    pred_log_future = prior_future + alpha * pred_res_future
    
    if t_m == 'cyclic':
        pred_trans_future = global_trans[s_start + W : s_start + W + T_future]
    elif t_m == 'constant_velocity':
        trans_ext = simple_forecast(obs_trans, num_observed + T_future, 'constant_velocity')
        pred_trans_future = trans_ext[num_observed:]
    elif t_m == 'hankel':
        trans_ext, _ = hankel_dmd_forecast(obs_trans, num_observed + T_future, delay=20, rank='auto')
        pred_trans_future = trans_ext[num_observed:]
        
    pred_quat_future = log_to_quat(pred_log_future.reshape(T_future, K, 3))
    
    save_dict = {
        "pred_local_rotation": pred_quat_future,
        "gt_local_rotation": local_rot[num_observed:],
        "pred_global_trans": pred_trans_future,
        "gt_global_trans": global_trans[num_observed:],
        "pred_log_rot": pred_log_future.reshape(T_future, K, 3),
        "gt_log_rot": log_rot[num_observed:],
        "selected_source_start": int(s_start),
        "selected_context_window": int(W),
        "selected_residual_method": res_m,
        "selected_global_trans_method": t_m,
        "nodes": nodes_rest,
        "parents": parents,
        "timestamps_future": data_npz["timestamps"][num_observed:],
        "metadata_json": json.dumps({
            "W": int(W), "res_method": res_m, "trans_method": t_m, "alpha": float(alpha),
            "val_score": float(best_val_score)
        })
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    np.savez(args.output, **save_dict)
    
    gt_future_nodes = d_nodes[num_observed:]
    future_errs = []
    for i in range(T_future):
        p_quat = pred_quat_future[i]
        p_mat = quat_to_mat_np(p_quat)
        p_nodes = chain_product_transform_np(p_mat, nodes_rest, parents) + pred_trans_future[i]
        future_errs.append(np.mean(np.linalg.norm(p_nodes - gt_future_nodes[i], axis=-1)))
    
    metrics = {
        "mean_node_error": float(np.mean(future_errs)),
        "max_node_error": float(np.max(future_errs)),
        "trans_rmse": float(np.sqrt(np.mean((pred_trans_future - global_trans[num_observed:])**2))),
        "config": {"W": int(W), "res": res_m, "trans": t_m, "alpha": float(alpha)}
    }
    with open(args.metrics_output, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[!] Success: {args.output}")
    print(f"[*] Future Mean Node Error: {metrics['mean_node_error']:.6f}")

if __name__ == "__main__":
    main()
