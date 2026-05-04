import os
import numpy as np
import json
from argparse import ArgumentParser

def hankel_dmd_forecast(data, T_total, observed_ratio=0.8, delay=20, rank='auto'):
    """
    Perform Hankel DMD forecasting.
    data: [num_observed, D]
    T_total: total number of frames including future
    """
    m, D = data.shape
    num_observed = m
    T = T_total
    
    d = delay
    num_cols = m - d + 1
    
    if num_cols <= 1:
        raise ValueError(f"Not enough observed frames ({m}) for delay ({d}).")

    H = np.zeros((d * D, num_cols))
    for i in range(d):
        H[i*D : (i+1)*D, :] = data[i : i + num_cols].T
    
    X = H[:, :-1]
    Y = H[:, 1:]
    
    U, S, Vh = np.linalg.svd(X, full_matrices=False)
    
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
    
    A_tilde = U_r.T @ Y @ V_r @ np.linalg.inv(S_r)
    eigvals, eigvecs = np.linalg.eig(A_tilde)
    Phi = Y @ V_r @ np.linalg.inv(S_r) @ eigvecs
    b = np.linalg.lstsq(Phi, H[:, 0], rcond=None)[0]
    
    forecast_H = []
    for t in range(T):
        h_t = Phi @ (eigvals**t * b)
        forecast_H.append(h_t.real)
    
    forecast_H = np.array(forecast_H) # [T, d*D]
    pred_data = forecast_H[:, :D]
    
    return pred_data, r

def simple_forecast(data, T_total, method='constant_velocity'):
    """
    data: [num_observed, D]
    """
    m, D = data.shape
    num_observed = m
    T_future = T_total - num_observed
    
    if method == 'constant_velocity':
        # Last velocity
        v = data[-1] - data[-2] if m > 1 else np.zeros(D)
        future = []
        for i in range(1, T_future + 1):
            future.append(data[-1] + v * i)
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
    
    else:
        raise ValueError(f"Unknown method {method}")

def bone_projection(pos, nodes_rest, parents):
    """
    pos: [K, 3]
    nodes_rest: [K, 3]
    parents: [K]
    """
    K = pos.shape[0]
    new_pos = np.copy(pos)
    
    # Find root
    roots = np.where(parents == -1)[0]
    if len(roots) == 0:
        return new_pos # Cannot project without root
    
    # Simple BFS for projection
    from collections import deque
    queue = deque(roots)
    visited = set(roots)
    
    # Canonical bone lengths
    rest_lengths = {}
    for i in range(K):
        p = parents[i]
        if p != -1:
            rest_lengths[i] = np.linalg.norm(nodes_rest[i] - nodes_rest[p])
            
    # Successors
    adj = {i: [] for i in range(K)}
    for i, p in enumerate(parents):
        if p != -1:
            adj[p].append(i)
            
    while queue:
        curr_p = queue.popleft()
        for curr_c in adj[curr_p]:
            if curr_c not in visited:
                # Project curr_c relative to curr_p
                vec = new_pos[curr_c] - new_pos[curr_p]
                dist = np.linalg.norm(vec)
                if dist < 1e-6:
                    # If collapsed, use rest direction
                    vec = nodes_rest[curr_c] - nodes_rest[curr_p]
                    dist = np.linalg.norm(vec)
                
                target_dist = rest_lengths[curr_c]
                new_pos[curr_c] = new_pos[curr_p] + (vec / dist) * target_dist
                
                visited.add(curr_c)
                queue.append(curr_c)
                
    return new_pos

def calculate_metrics(gt, pred, nodes, parents):
    T, K, _ = gt.shape
    diff = gt - pred
    l2_err = np.linalg.norm(diff, axis=-1)
    
    def get_edge_lengths(pos):
        child_idx = np.arange(1, K)
        parent_idx = parents[1:]
        return np.linalg.norm(pos[:, child_idx] - pos[:, parent_idx], axis=-1)

    gt_lengths = get_edge_lengths(gt)
    pred_lengths = get_edge_lengths(pred)
    
    metrics = {
        "mse": float(np.mean(diff**2)),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mean_l2_error": float(np.mean(l2_err)),
        "median_l2_error": float(np.median(l2_err)),
        "max_l2_error": float(np.max(l2_err)),
        "mean_edge_length_error": float(np.mean(np.abs(gt_lengths - pred_lengths))),
        "mean_bone_stretch_ratio_error": float(np.mean(np.abs(pred_lengths / np.maximum(gt_lengths, 1e-6) - 1.0))),
        "nan_count": int(np.isnan(pred).sum())
    }
    return metrics

def main():
    parser = ArgumentParser(description="Root-relative articulated forecasting for RigGS nodes")
    parser.add_argument("--input_npz", type=str, required=True)
    parser.add_argument("--observed_ratio", type=float, default=0.8)
    parser.add_argument("--delay", type=int, default=20)
    parser.add_argument("--rank", type=str, default="auto")
    parser.add_argument("--root_index", type=str, default="auto")
    parser.add_argument("--root_method", choices=["hankel", "constant_velocity", "linear", "polynomial2"], default="hankel")
    parser.add_argument("--local_method", choices=["hankel", "constant_velocity", "linear", "polynomial2"], default="hankel")
    parser.add_argument("--bone_project", action="store_true")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--metrics_output", type=str, required=True)
    
    args = parser.parse_args()
    
    data_npz = np.load(args.input_npz)
    d_nodes = data_npz["d_nodes"] # [T, K, 3]
    nodes_rest = data_npz["nodes"] # [K, 3]
    parents = data_npz["parents"] # [K]
    timestamps = data_npz["timestamps"] # [T]
    
    T, K, _ = d_nodes.shape
    num_observed = int(T * args.observed_ratio)
    
    if args.root_index == "auto":
        roots = np.where(parents == -1)[0]
        root_idx = roots[0] if len(roots) > 0 else 0
    else:
        root_idx = int(args.root_index)
        
    print(f"[*] Root index: {root_idx}")
    
    # Decompose
    root_pos = d_nodes[:, root_idx] # [T, 3]
    rel_nodes = d_nodes - root_pos[:, None, :] # [T, K, 3]
    
    obs_root = root_pos[:num_observed]
    obs_rel = rel_nodes[:num_observed].reshape(num_observed, -1)
    
    # Forecast Root
    if args.root_method == 'hankel':
        pred_root, r_root = hankel_dmd_forecast(obs_root, T, args.observed_ratio, args.delay, args.rank)
    else:
        pred_root = simple_forecast(obs_root, T, args.root_method)
        r_root = 0
        
    # Forecast Local
    if args.local_method == 'hankel':
        pred_rel_flat, r_local = hankel_dmd_forecast(obs_rel, T, args.observed_ratio, args.delay, args.rank)
    else:
        pred_rel_flat = simple_forecast(obs_rel, T, args.local_method)
        r_local = 0
        
    pred_rel = pred_rel_flat.reshape(T, K, 3)
    
    # Reconstruct
    pred_d_nodes = pred_root[:, None, :] + pred_rel # [T, K, 3]
    pred_d_nodes_raw = np.copy(pred_d_nodes)
    
    # Bone Projection
    if args.bone_project:
        print("[*] Applying bone projection...")
        for t in range(T):
            pred_d_nodes[t] = bone_projection(pred_d_nodes[t], nodes_rest, parents)
        pred_d_nodes_projected = np.copy(pred_d_nodes)
    else:
        pred_d_nodes_projected = None

    # Future slice
    future_indices = np.arange(num_observed, T)
    gt_future = d_nodes[future_indices]
    pred_future = pred_d_nodes[future_indices]
    
    # Metrics
    if args.bone_project:
        print("[*] Calculating metrics for projected version...")
        metrics = calculate_metrics(gt_future, pred_future, nodes_rest, parents)
        
        print("[*] Calculating metrics for raw version...")
        metrics_raw = calculate_metrics(gt_future, pred_d_nodes_raw[future_indices], nodes_rest, parents)
        metrics["raw_mean_l2_error"] = metrics_raw["mean_l2_error"]
        metrics["raw_max_l2_error"] = metrics_raw["max_l2_error"]
        metrics["raw_edge_length_error"] = metrics_raw["mean_edge_length_error"]
        
        print(f"[*] Raw Mean Node Error: {metrics['raw_mean_l2_error']:.6f}")
        print(f"[*] Projected Mean Node Error: {metrics['mean_l2_error']:.6f}")
        print(f"[*] Raw Edge Length Error: {metrics['raw_edge_length_error']:.6f}")
        print(f"[*] Projected Edge Length Error: {metrics['mean_edge_length_error']:.6f}")
    else:
        metrics = calculate_metrics(gt_future, pred_future, nodes_rest, parents)
        print(f"[*] Mean Node Error: {metrics['mean_l2_error']:.6f}")
        print(f"[*] Max Node Error: {metrics['max_l2_error']:.6f}")
        print(f"[*] Edge Length Error: {metrics['mean_edge_length_error']:.6f}")
    
    metrics["root_rmse"] = float(np.sqrt(np.mean((root_pos[future_indices] - pred_root[future_indices])**2)))
    metrics["rel_rmse"] = float(np.sqrt(np.mean((rel_nodes[future_indices] - pred_rel[future_indices])**2)))
    metrics["rank_root"] = int(r_root)
    metrics["rank_local"] = int(r_local)
    
    # Save NPZ
    save_dict = {
        "pred_d_nodes": pred_future,
        "gt_d_nodes": gt_future,
        "pred_root_pos": pred_root[future_indices],
        "gt_root_pos": root_pos[future_indices],
        "pred_rel_nodes": pred_rel[future_indices],
        "gt_rel_nodes": rel_nodes[future_indices],
        "nodes": nodes_rest,
        "parents": parents,
        "timestamps_future": timestamps[future_indices],
        "root_index": int(root_idx),
        "metadata_json": json.dumps({
            "root_method": args.root_method,
            "local_method": args.local_method,
            "bone_project": args.bone_project,
            "observed_ratio": args.observed_ratio
        })
    }
    if args.bone_project:
        save_dict["pred_d_nodes_raw"] = pred_d_nodes_raw[future_indices]
        save_dict["pred_d_nodes_projected"] = pred_d_nodes_projected[future_indices]
        
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    np.savez(args.output, **save_dict)
    
    with open(args.metrics_output, "w") as f:
        json.dump(metrics, f, indent=2)
        
    print(f"\n[!] Success: {args.output}")

if __name__ == "__main__":
    main()
