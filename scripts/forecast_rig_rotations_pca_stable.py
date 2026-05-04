import os
import numpy as np
import json
import csv
from argparse import ArgumentParser
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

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
    mask = theta > 1e-6
    v = np.zeros_like(l)
    
    # Use where to avoid division by zero and handle masking
    safe_theta = np.where(mask, theta, 1.0)
    v = l / safe_theta * np.sin(safe_theta / 2)
    v = np.where(mask, v, 0.0)
    
    w = np.cos(theta / 2)
    q = np.concatenate([w, v], axis=-1)
    # Ensure unit quaternion
    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)
    return q

def enforce_quat_continuity(q):
    # q: [T, K, 4]
    T, K, _ = q.shape
    q_cont = np.copy(q)
    for t in range(1, T):
        dot = np.sum(q_cont[t] * q_cont[t-1], axis=-1, keepdims=True)
        q_cont[t] = np.where(dot < 0, -q_cont[t], q_cont[t])
    return q_cont

def hankel_dmd_forecast(data, T_total, delay=20, rank='auto'):
    m, D = data.shape
    T = T_total
    d = delay
    num_cols = m - d + 1
    if num_cols <= 1:
        # Fallback to constant if not enough data
        return np.tile(data[-1:], (T, 1))
    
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
    
    # A_tilde = U_r.T @ Y @ V_r @ inv(S_r)
    inv_S_r = np.linalg.inv(S_r)
    A_tilde = U_r.T @ Y @ V_r @ inv_S_r
    
    eigvals, eigvecs = np.linalg.eig(A_tilde)
    Phi = Y @ V_r @ inv_S_r @ eigvecs
    b = np.linalg.lstsq(Phi, H[:, 0], rcond=None)[0]
    
    forecast_data = []
    for t in range(T):
        h_t = Phi @ (eigvals**t * b)
        forecast_data.append(h_t.real[:D])
        
    return np.array(forecast_data)

def forecast_method(train_data, T_forecast, method='constant_velocity'):
    """
    train_data: [T_obs, D]
    T_forecast: how many steps to forecast ahead (including observed indices if needed)
    Returns: [T_forecast, D]
    """
    T_obs, D = train_data.shape
    
    if method == 'constant_velocity':
        # Extrapolate from last two frames
        if T_obs < 2:
             return np.tile(train_data[-1:], (T_forecast, 1))
        v = train_data[-1] - train_data[-2]
        pred = []
        for t in range(T_forecast):
            pred.append(train_data[-1] + (t + 1) * v)
        return np.array(pred)

    elif method == 'linear':
        # Linear fit on all observed data
        t_obs = np.arange(T_obs).reshape(-1, 1)
        preds = []
        for i in range(D):
            coeffs = np.polyfit(t_obs.flatten(), train_data[:, i], 1)
            p = np.poly1d(coeffs)
            preds.append(p(np.arange(T_obs, T_obs + T_forecast)))
        return np.array(preds).T

    elif method == 'diagonal_ar2':
        # Independent AR(2) for each dimension: x_t = a*x_{t-1} + b*x_{t-2} + c
        if T_obs < 3:
             return np.tile(train_data[-1:], (T_forecast, 1))
        preds = []
        for i in range(D):
            x = train_data[:, i]
            X = np.column_stack([x[1:-1], x[:-2], np.ones(T_obs - 2)])
            y = x[2:]
            try:
                coeffs = np.linalg.lstsq(X, y, rcond=None)[0]
                a, b, c = coeffs
                curr_seq = list(x)
                for _ in range(T_forecast):
                    next_val = a * curr_seq[-1] + b * curr_seq[-2] + c
                    curr_seq.append(next_val)
                preds.append(curr_seq[T_obs:])
            except:
                preds.append(np.tile(x[-1], T_forecast))
        return np.array(preds).T

    elif method == 'ridge_ar2':
        # Coupled AR(2) with Ridge
        if T_obs < 3:
             return np.tile(train_data[-1:], (T_forecast, 1))
        X1 = train_data[1:-1] # [T-2, D]
        X2 = train_data[:-2]  # [T-2, D]
        X = np.column_stack([X1, X2, np.ones(T_obs - 2)]) # [T-2, 2*D + 1]
        Y = train_data[2:] # [T-2, D]
        
        clf = Ridge(alpha=1.0)
        clf.fit(X, Y)
        
        curr_seq = list(train_data)
        for _ in range(T_forecast):
            inp = np.concatenate([curr_seq[-1], curr_seq[-2], [1.0]]).reshape(1, -1)
            next_val = clf.predict(inp)[0]
            curr_seq.append(next_val)
        return np.array(curr_seq[T_obs:])

    elif method == 'hankel':
        full_pred = hankel_dmd_forecast(train_data, T_obs + T_forecast, delay=min(20, T_obs//2))
        return full_pred[T_obs:]

    else:
        # fallback to constant
        return np.tile(train_data[-1:], (T_forecast, 1))

def main():
    parser = ArgumentParser(description="PCA-compressed stable pose forecasting for RigGS")
    parser.add_argument("--input_npz", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--use_correction", action="store_true")
    parser.add_argument("--use_scaling", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load data
    data_npz = np.load(args.input_npz)
    local_rot = data_npz["local_rotation"] # [T, K, 4]
    global_trans = data_npz["global_trans"] # [T, 3]
    nodes = data_npz["nodes"]
    parents = data_npz["parents"]
    timestamps = data_npz["timestamps"]
    
    T, K, _ = local_rot.shape
    
    # Process rotations to log-space
    local_rot_cont = enforce_quat_continuity(local_rot)
    log_rot = quat_to_log(local_rot_cont) # [T, K, 3]
    
    # Flatten state
    full_state = np.column_stack([log_rot.reshape(T, -1), global_trans]) # [T, 3*K + 3]
    
    # Splitting according to instructions
    obs_frames = 160
    train_frames = 130
    val_frames = obs_frames - train_frames # 30
    future_frames = T - obs_frames # 40
    
    obs_state = full_state[:obs_frames]
    train_state = full_state[:train_frames]
    val_state = full_state[train_frames:obs_frames]
    
    pca_dims = [4, 6, 8, 12, 16, 24, 32, 40, 48]
    methods = ['constant_velocity', 'linear', 'diagonal_ar2', 'ridge_ar2', 'hankel']
    
    results = []
    
    print(f"[*] Starting PCA dimension sweep and internal validation (use_correction={args.use_correction}, use_scaling={args.use_scaling})...")
    
    best_val_error = float('inf')
    best_config = None
    
    for dim in pca_dims:
        if dim > train_state.shape[0] or dim > train_state.shape[1]:
            continue
            
        scaler = StandardScaler() if args.use_scaling else None
        if scaler:
            train_state_scaled = scaler.fit_transform(train_state)
            val_state_scaled = scaler.transform(val_state)
        else:
            train_state_scaled = train_state
            val_state_scaled = val_state

        pca = PCA(n_components=dim)
        pca.fit(train_state_scaled)
        
        train_pca = pca.transform(train_state_scaled)
        val_pca_gt = pca.transform(val_state_scaled)
        
        for method in methods:
            pred_pca = forecast_method(train_pca, val_frames, method=method)
            
            bias = np.zeros(dim)
            drifts = np.zeros(dim)
            
            if args.use_correction:
                win = 15
                if train_frames > win * 2:
                    short_train = train_pca[:-win]
                    short_val_gt = train_pca[-win:]
                    short_pred = forecast_method(short_train, win, method=method)
                    residual = short_val_gt - short_pred
                    bias = np.mean(residual, axis=0)
                    t_idx = np.arange(1, win + 1).reshape(-1, 1)
                    for i in range(dim):
                        d = np.linalg.lstsq(t_idx, residual[:, i], rcond=None)[0][0]
                        drifts[i] = d
                
                t_val_idx = np.arange(win + 1, win + 1 + val_frames).reshape(-1, 1)
                pred_pca = pred_pca + bias + t_val_idx.flatten()[:, None] * drifts

            # Recon error in original space
            pred_state_scaled = pca.inverse_transform(pred_pca)
            if scaler:
                pred_state = scaler.inverse_transform(pred_state_scaled)
            else:
                pred_state = pred_state_scaled
                
            orig_error = np.mean((pred_state - val_state)**2)
            
            results.append({
                "dim": dim,
                "method": method,
                "val_orig_mse": float(orig_error),
                "use_correction": args.use_correction,
                "use_scaling": args.use_scaling
            })
            
            if orig_error < best_val_error:
                best_val_error = orig_error
                best_config = {
                    "dim": dim, 
                    "method": method,
                }
                
    print(f"[*] Best config: {best_config['dim']} {best_config['method']} with validation MSE: {best_val_error:.6f}")
    
    # 2. Refit using all observed frames 0 to 159
    best_dim = best_config["dim"]
    best_method = best_config["method"]
    
    scaler_final = StandardScaler() if args.use_scaling else None
    if scaler_final:
        obs_state_scaled = scaler_final.fit_transform(obs_state)
    else:
        obs_state_scaled = obs_state

    pca_final = PCA(n_components=best_dim)
    pca_final.fit(obs_state_scaled)
    obs_pca = pca_final.transform(obs_state_scaled)
    
    pred_pca_future = forecast_method(obs_pca, future_frames, method=best_method)
    
    if args.use_correction:
        win = 15
        short_train = obs_pca[:-win]
        short_val_gt = obs_pca[-win:]
        short_pred = forecast_method(short_train, win, method=best_method)
        residual = short_val_gt - short_pred
        final_bias = np.mean(residual, axis=0)
        t_idx = np.arange(1, win + 1).reshape(-1, 1)
        final_drifts = np.zeros(best_dim)
        for i in range(best_dim):
            d = np.linalg.lstsq(t_idx, residual[:, i], rcond=None)[0][0]
            final_drifts[i] = d
        t_future_idx = np.arange(win + 1, win + 1 + future_frames)
        pred_pca_future = pred_pca_future + final_bias + t_future_idx[:, None] * final_drifts

    pred_state_future_scaled = pca_final.inverse_transform(pred_pca_future)
    if scaler_final:
        pred_state_future = scaler_final.inverse_transform(pred_state_future_scaled)
    else:
        pred_state_future = pred_state_future_scaled
    
    # 3. Convert predicted log rotations back to quaternions
    pred_log_rot = pred_state_future[:, :-3].reshape(future_frames, K, 3)
    pred_trans = pred_state_future[:, -3:]
    
    pred_quat = log_to_quat(pred_log_rot)
    
    # 4. Metrics on future pose
    future_state_gt = full_state[obs_frames:]
    future_trans_gt = future_state_gt[:, -3:]
    future_quat_gt = local_rot[obs_frames:]
    
    dot = np.abs(np.sum(pred_quat * future_quat_gt, axis=-1))
    dot = np.clip(dot, 0.0, 1.0)
    angular_err = 2 * np.arccos(dot) * 180 / np.pi # [T_future, K]
    
    trans_rmse = np.sqrt(np.mean((pred_trans - future_trans_gt)**2))
    
    final_metrics = {
        "best_dim": best_dim,
        "best_method": best_method,
        "use_correction": args.use_correction,
        "use_scaling": args.use_scaling,
        "val_mse": float(best_val_error),
        "future_mean_angular_error_deg": float(np.mean(angular_err)),
        "future_max_angular_error_deg": float(np.max(angular_err)),
        "future_trans_rmse": float(trans_rmse),
        "future_quat_l2_error": float(np.mean(np.linalg.norm(pred_quat - future_quat_gt, axis=-1))),
    }
    
    print(f"[*] Future Mean Angular Error: {final_metrics['future_mean_angular_error_deg']:.4f} deg")

    # 5. Save results
    save_path = os.path.join(args.output_dir, "pca_stable_rotation_forecast_80_20.npz")
    np.savez(save_path,
        pred_local_rotation=pred_quat,
        gt_local_rotation=future_quat_gt,
        pred_global_trans=pred_trans,
        gt_global_trans=future_trans_gt,
        nodes=nodes,
        parents=parents,
        timestamps_future=timestamps[obs_frames:],
        metadata_json=json.dumps(final_metrics)
    )
    
    with open(os.path.join(args.output_dir, "pca_stable_rotation_forecast_metrics_80_20.json"), "w") as f:
        json.dump(final_metrics, f, indent=2)
    with open(os.path.join(args.output_dir, "best_config.json"), "w") as f:
        json.dump(best_config, f, indent=2)
    if results:
        keys = results[0].keys()
        with open(os.path.join(args.output_dir, "pca_stable_summary.csv"), "w", newline='') as f:
            dict_writer = csv.DictWriter(f, keys)
            dict_writer.writeheader()
            dict_writer.writerows(results)
    
    print(f"\n[!] Success: Results saved in {args.output_dir}")

if __name__ == "__main__":
    main()
