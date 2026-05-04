import os
import numpy as np
import json
from argparse import ArgumentParser

def hankel_dmd_forecast(data, T_total, observed_ratio=0.8, delay=20, rank='auto'):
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
    forecast_H = np.array(forecast_H)
    pred_data = forecast_H[:, :D]
    return pred_data, r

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
    # Ensure unit quaternion
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return q

def enforce_quat_continuity(q):
    # q: [T, K, 4]
    T, K, _ = q.shape
    q_cont = np.copy(q)
    for t in range(1, T):
        dot = np.sum(q_cont[t] * q_cont[t-1], axis=-1, keepdims=True)
        q_cont[t] = np.where(dot < 0, -q_cont[t], q_cont[t])
    return q_cont

def main():
    parser = ArgumentParser(description="Hankel DMD forecasting for RigGS rotations (log space)")
    parser.add_argument("--input_npz", type=str, required=True)
    parser.add_argument("--observed_ratio", type=float, default=0.8)
    parser.add_argument("--delay", type=int, default=20)
    parser.add_argument("--rank", type=str, default="auto")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--metrics_output", type=str, required=True)
    args = parser.parse_args()

    data_npz = np.load(args.input_npz)
    local_rot = data_npz["local_rotation"] # [T, K, 4]
    global_trans = data_npz["global_trans"] # [T, 3]
    nodes = data_npz["nodes"]
    parents = data_npz["parents"]
    timestamps = data_npz["timestamps"]
    
    T, K, _ = local_rot.shape
    num_observed = int(T * args.observed_ratio)
    
    # Process rotations
    local_rot_cont = enforce_quat_continuity(local_rot)
    log_rot = quat_to_log(local_rot_cont) # [T, K, 3]
    
    obs_log = log_rot[:num_observed].reshape(num_observed, -1)
    obs_trans = global_trans[:num_observed]
    
    # Forecast
    print(f"[*] Forecasting rotations (log space)...")
    pred_log_flat, r_rot = hankel_dmd_forecast(obs_log, T, args.observed_ratio, args.delay, args.rank)
    pred_log = pred_log_flat.reshape(T, K, 3)
    
    print(f"[*] Forecasting global translation...")
    pred_trans, r_trans = hankel_dmd_forecast(obs_trans, T, args.observed_ratio, args.delay, args.rank)
    
    pred_quat = log_to_quat(pred_log)
    
    # Future slice
    future_indices = np.arange(num_observed, T)
    gt_quat_future = local_rot[future_indices]
    pred_quat_future = pred_quat[future_indices]
    gt_trans_future = global_trans[future_indices]
    pred_trans_future = pred_trans[future_indices]
    
    # Metrics
    # Angular error in degrees
    # theta = 2 * arccos(|q1 . q2|)
    dot = np.abs(np.sum(pred_quat_future * gt_quat_future, axis=-1))
    dot = np.clip(dot, 0.0, 1.0)
    angular_err = 2 * np.arccos(dot) * 180 / np.pi # [T_future, K]
    
    trans_rmse = np.sqrt(np.mean((pred_trans_future - gt_trans_future)**2))
    
    metrics = {
        "mean_angular_error_deg": float(np.mean(angular_err)),
        "max_angular_error_deg": float(np.max(angular_err)),
        "trans_rmse": float(trans_rmse),
        "quat_l2_error": float(np.mean(np.linalg.norm(pred_quat_future - gt_quat_future, axis=-1))),
        "quat_norm_mean": float(np.mean(np.linalg.norm(pred_quat_future, axis=-1))),
        "nan_count": int(np.isnan(pred_quat_future).sum() + np.isnan(pred_trans_future).sum())
    }
    
    print(f"[*] Mean Angular Error: {metrics['mean_angular_error_deg']:.4f} deg")
    print(f"[*] Trans RMSE: {metrics['trans_rmse']:.6f}")
    
    # Save NPZ
    save_dict = {
        "pred_local_rotation": pred_quat_future,
        "gt_local_rotation": gt_quat_future,
        "pred_global_trans": pred_trans_future,
        "gt_global_trans": gt_trans_future,
        "pred_log_rot": pred_log[future_indices],
        "gt_log_rot": log_rot[future_indices],
        "nodes": nodes,
        "parents": parents,
        "timestamps_future": timestamps[future_indices],
        "metadata_json": json.dumps({
            "observed_ratio": float(args.observed_ratio),
            "delay": int(args.delay),
            "rank_rot": int(r_rot),
            "rank_trans": int(r_trans)
        })
    }
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    np.savez(args.output, **save_dict)
    
    with open(args.metrics_output, "w") as f:
        json.dump(metrics, f, indent=2)
        
    print(f"\n[!] Success: {args.output}")

if __name__ == "__main__":
    main()
