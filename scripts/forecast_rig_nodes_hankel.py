import os
import numpy as np
import json
from argparse import ArgumentParser

def hankel_dmd_forecast(data, observed_ratio=0.8, delay=20, rank='auto'):
    """
    Perform Hankel DMD forecasting.
    data: [T, D] where D is flattened dimension (K*3)
    observed_ratio: ratio of frames to use for fitting
    delay: number of delays for Hankel matrix
    rank: rank for SVD truncation
    """
    T, D = data.shape
    num_observed = int(T * observed_ratio)
    obs_data = data[:num_observed] # [num_observed, D]
    
    # Construct Hankel matrix
    # H = [x1, x2, ..., x_{m-d+1}]
    #     [x2, x3, ..., x_{m-d+2}]
    #     ...
    #     [xd, x_{d+1}, ..., xm]
    # where m = num_observed, d = delay
    
    m = num_observed
    d = delay
    num_cols = m - d + 1
    
    if num_cols <= 1:
        raise ValueError(f"Not enough observed frames ({m}) for delay ({d}). Increase observed_ratio or decrease delay.")

    H = np.zeros((d * D, num_cols))
    for i in range(d):
        H[i*D : (i+1)*D, :] = obs_data[i : i + num_cols].T
    
    # DMD on H
    # H1 = H[:, :-1], H2 = H[:, 1:]
    X = H[:, :-1]
    Y = H[:, 1:]
    
    U, S, Vh = np.linalg.svd(X, full_matrices=False)
    
    if rank == 'auto':
        # Simple heuristic: keep 99.9% of energy
        energy = np.cumsum(S**2) / np.sum(S**2)
        r = np.argmax(energy > 0.999) + 1
        r = min(r, X.shape[1] - 1)
    else:
        r = int(rank)
        r = min(r, X.shape[1] - 1)
        
    U_r = U[:, :r]
    S_r = np.diag(S[:r])
    V_r = Vh[:r, :].T.conj()
    
    # Koopman operator A_tilde = U_r' * Y * V_r * S_r^-1
    A_tilde = U_r.T @ Y @ V_r @ np.linalg.inv(S_r)
    
    # Eigen decomposition
    eigvals, eigvecs = np.linalg.eig(A_tilde)
    
    # DMD modes Phi = Y * V_r * S_r^-1 * eigvecs
    Phi = Y @ V_r @ np.linalg.inv(S_r) @ eigvecs
    
    # Initial amplitudes b = Phi \ H[:, 0]
    b = np.linalg.lstsq(Phi, H[:, 0], rcond=None)[0]
    
    # Forecast
    # H_t = Phi * (eigvals^t) * b
    # We want to forecast from t=0 to T-1
    # But H_t corresponds to the delay window starting at t
    # The last vector in H_t is the prediction for t + d - 1
    
    forecast_H = []
    for t in range(T):
        h_t = Phi @ (eigvals**t * b)
        forecast_H.append(h_t.real)
    
    forecast_H = np.array(forecast_H) # [T, d*D]
    
    # Extract predictions
    # h_t = [x_t, x_{t+1}, ..., x_{t+d-1}]
    # We can take the first D elements of h_t as prediction for x_t
    pred_data = forecast_H[:, :D]
    
    return pred_data, r

def calculate_metrics(gt, pred, nodes, parents):
    """
    gt: [T_future, K, 3]
    pred: [T_future, K, 3]
    nodes: [K, 3] (rest)
    parents: [K]
    """
    T, K, _ = gt.shape
    
    # Position errors
    diff = gt - pred # [T, K, 3]
    l2_err = np.linalg.norm(diff, axis=-1) # [T, K]
    
    metrics = {
        "mse": float(np.mean(diff**2)),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mean_l2_error": float(np.mean(l2_err)),
        "median_l2_error": float(np.median(l2_err)),
        "max_l2_error": float(np.max(l2_err)),
        "per_timestep_mean_error": [float(x) for x in np.mean(l2_err, axis=1)],
        "per_node_mean_error": [float(x) for x in np.mean(l2_err, axis=0)],
        "nan_count": int(np.isnan(pred).sum())
    }
    
    # Edge length errors
    def get_edge_lengths(pos):
        # pos: [T, K, 3]
        child_idx = np.arange(1, K)
        parent_idx = parents[1:]
        child_pos = pos[:, child_idx]
        parent_pos = pos[:, parent_idx]
        lengths = np.linalg.norm(child_pos - parent_pos, axis=-1) # [T, K-1]
        return lengths

    gt_lengths = get_edge_lengths(gt) # [T, K-1]
    pred_lengths = get_edge_lengths(pred) # [T, K-1]
    
    length_diff = gt_lengths - pred_lengths
    metrics["mean_edge_length_error"] = float(np.mean(np.abs(length_diff)))
    
    # Bone stretch ratio: pred_length / gt_length
    # Avoid division by zero
    gt_lengths_safe = np.where(gt_lengths == 0, 1e-6, gt_lengths)
    stretch_ratio = pred_lengths / gt_lengths_safe
    metrics["mean_bone_stretch_ratio_error"] = float(np.mean(np.abs(stretch_ratio - 1.0)))
    
    return metrics

def main():
    parser = ArgumentParser(description="Hankel DMD forecasting for RigGS nodes")
    parser.add_argument("--input_npz", type=str, required=True)
    parser.add_argument("--observed_ratio", type=float, default=0.8)
    parser.add_argument("--delay", type=int, default=20)
    parser.add_argument("--rank", type=str, default="auto")
    parser.add_argument("--target", type=str, choices=["delta_nodes", "d_nodes"], default="delta_nodes")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--metrics_output", type=str, required=True)
    
    args = parser.parse_args()
    
    print(f"[*] Loading input data: {args.input_npz}")
    data_npz = np.load(args.input_npz)
    
    nodes = data_npz["nodes"] # [K, 3]
    parents = data_npz["parents"] # [K]
    timestamps = data_npz["timestamps"] # [T]
    
    target_data = data_npz[args.target] # [T, K, 3]
    T, K, _ = target_data.shape
    D = K * 3
    
    print(f"[*] Target: {args.target}, Shape: {target_data.shape}")
    
    flattened_data = target_data.reshape(T, D)
    
    print(f"[*] Running Hankel DMD (delay={args.delay}, rank={args.rank})...")
    pred_flattened, r_used = hankel_dmd_forecast(flattened_data, args.observed_ratio, args.delay, args.rank)
    
    num_observed = int(T * args.observed_ratio)
    future_indices = np.arange(num_observed, T)
    
    pred_target_future = pred_flattened[future_indices].reshape(-1, K, 3)
    gt_target_future = target_data[future_indices]
    
    if args.target == "delta_nodes":
        pred_d_nodes_future = nodes[None, :, :] + pred_target_future
        gt_d_nodes_future = nodes[None, :, :] + gt_target_future
        pred_delta_nodes_future = pred_target_future
        gt_delta_nodes_future = gt_target_future
    else:
        pred_d_nodes_future = pred_target_future
        gt_d_nodes_future = gt_target_future
        pred_delta_nodes_future = pred_d_nodes_future - nodes[None, :, :]
        gt_delta_nodes_future = gt_d_nodes_future - nodes[None, :, :]
        
    print(f"[*] Calculating metrics for {len(future_indices)} future frames...")
    metrics = calculate_metrics(gt_d_nodes_future, pred_d_nodes_future, nodes, parents)
    metrics["rank_used"] = int(r_used)
    metrics["delay_used"] = int(args.delay)
    metrics["observed_ratio"] = float(args.observed_ratio)
    
    print(f"[*] Position RMSE: {metrics['rmse']:.6f}")
    print(f"[*] Mean Node Error: {metrics['mean_l2_error']:.6f}")
    print(f"[*] Max Node Error: {metrics['max_l2_error']:.6f}")
    print(f"[*] Edge Length Error: {metrics['mean_edge_length_error']:.6f}")
    print(f"[*] NaN Check: {metrics['nan_count']} NaNs found.")

    # Save NPZ
    save_dict = {
        "pred_d_nodes": pred_d_nodes_future,
        "gt_d_nodes": gt_d_nodes_future,
        "pred_delta_nodes": pred_delta_nodes_future,
        "gt_delta_nodes": gt_delta_nodes_future,
        "nodes": nodes,
        "parents": parents,
        "timestamps_future": timestamps[future_indices],
        "metadata_json": json.dumps({
            "target": args.target,
            "rank": int(r_used),
            "delay": int(args.delay),
            "observed_ratio": float(args.observed_ratio),
            "future_frames": int(len(future_indices))
        })
    }
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    np.savez(args.output, **save_dict)
    
    # Save Metrics
    os.makedirs(os.path.dirname(args.metrics_output), exist_ok=True)
    with open(args.metrics_output, "w") as f:
        json.dump(metrics, f, indent=2)
        
    print(f"\n[!] Success:")
    print(f"    - Forecast NPZ: {args.output}")
    print(f"    - Metrics JSON: {args.metrics_output}")

if __name__ == "__main__":
    main()
