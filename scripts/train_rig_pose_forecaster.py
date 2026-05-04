import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
from argparse import ArgumentParser
import matplotlib.pyplot as plt

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.forecast_rig_rotations_cyclic_residual import quat_to_log, log_to_quat, enforce_quat_continuity

class GRUForecaster(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout=0.1):
        super(GRUForecaster, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim, input_dim)
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])

class MLPResidualForecaster(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, window_size, dropout=0.1):
        super(MLPResidualForecaster, self).__init__()
        self.input_dim = input_dim
        self.window_size = window_size
        layers = []
        layers.append(nn.Linear(input_dim * window_size, hidden_dim))
        layers.append(nn.ReLU())
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)
        self.fc = nn.Linear(hidden_dim, input_dim)
    def forward(self, x):
        B, W, D = x.shape
        feat = self.net(x.reshape(B, -1))
        return self.fc(feat) + x[:, -1, :]

def prepare_data(input_npz, T_train_end=130):
    data = np.load(input_npz)
    local_rot = data["local_rotation"]
    global_trans = data["global_trans"]
    local_rot_cont = enforce_quat_continuity(local_rot)
    log_rot = quat_to_log(local_rot_cont)
    T, K, _ = log_rot.shape
    state = np.concatenate([log_rot.reshape(T, -1), global_trans], axis=-1)
    train_state = state[:T_train_end]
    mean = np.mean(train_state, axis=0)
    std = np.std(train_state, axis=0)
    std = np.maximum(std, 1e-2) # Robust epsilon
    norm_state = (state - mean) / std
    return norm_state, mean, std, data["nodes"], data["parents"], data["timestamps"]

def create_windows(data, window_size):
    X, Y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i : i + window_size]); Y.append(data[i + window_size])
    return np.array(X), np.array(Y)

def train_model(model, train_X, train_Y, val_context, val_gt, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.MSELoss()
    train_X_t = torch.from_numpy(train_X).float().to(device)
    train_Y_t = torch.from_numpy(train_Y).float().to(device)
    best_val_err = float('inf'); best_state_dict = None; patience_counter = 0
    train_losses = []
    
    for epoch in range(args.epochs):
        model.train(); optimizer.zero_grad()
        pred = model(train_X_t)
        loss = criterion(pred, train_Y_t)
        if args.smooth_weight > 0:
            loss += args.smooth_weight * criterion(pred - train_X_t[:, -1, :], train_Y_t - train_X_t[:, -1, :])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); train_losses.append(loss.item())
        
        if epoch % 50 == 0:
            model.eval()
            with torch.no_grad():
                curr = torch.from_numpy(val_context).float().to(device).unsqueeze(0)
                rollout = []; exploded = False
                for _ in range(len(val_gt)):
                    nxt = model(curr)
                    if torch.isnan(nxt).any() or torch.abs(nxt).max() > 100: exploded = True; break
                    rollout.append(nxt.cpu().numpy())
                    curr = torch.cat([curr[:, 1:, :], nxt.unsqueeze(1)], dim=1)
                
                if not exploded:
                    rollout_np = np.array(rollout).squeeze()
                    val_err = np.mean((rollout_np - val_gt)**2)
                else:
                    val_err = 1e10
                    
                if val_err < best_val_err:
                    best_val_err = val_err
                    best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    patience_counter = 0
                else: patience_counter += 1
            if patience_counter > args.patience // 50:
                print(f"[*] Early stopping at epoch {epoch}")
                break
                
    if best_state_dict: model.load_state_dict(best_state_dict)
    return train_losses, best_val_err

def main():
    parser = ArgumentParser()
    parser.add_argument("--input_npz", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_type", choices=["gru", "mlp_residual"], default="gru")
    parser.add_argument("--window_size", type=int, default=20)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--smooth_weight", type=float, default=0.1)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    norm_state, mean, std, nodes, parents, timestamps = prepare_data(args.input_npz, T_train_end=130)
    train_data = norm_state[:130]
    val_context = norm_state[130-args.window_size : 130]
    val_gt = norm_state[130:160]
    
    train_X, train_Y = create_windows(train_data, args.window_size)
    input_dim = norm_state.shape[1]
    if args.model_type == "gru":
        model = GRUForecaster(input_dim, args.hidden_dim, args.num_layers, args.dropout)
    else:
        model = MLPResidualForecaster(input_dim, args.hidden_dim, args.num_layers, args.window_size, args.dropout)

    print(f"[*] Training {args.model_type} model...")
    train_losses, best_val_err = train_model(model, train_X, train_Y, val_context, val_gt, args)
    
    print("[*] Fine-tuning on all 160 observed frames...")
    full_obs_data = norm_state[:160]
    full_X, full_Y = create_windows(full_obs_data, args.window_size)
    # Use context from 160 for rollout, but dummy val_gt
    args.lr = 3e-4
    _, _ = train_model(model, full_X, full_Y, val_context, val_gt, args) 
    
    model.eval(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        curr = torch.from_numpy(norm_state[160-args.window_size : 160]).float().to(device).unsqueeze(0)
        rollout_norm = []
        for _ in range(40):
            nxt = model(curr)
            rollout_norm.append(nxt.cpu().numpy())
            curr = torch.cat([curr[:, 1:, :], nxt.unsqueeze(1)], dim=1)
            
    rollout = np.array(rollout_norm).squeeze() * std + mean
    K = (input_dim - 3) // 3
    pred_log_rot = rollout[:, :K*3].reshape(40, K, 3)
    pred_trans = rollout[:, K*3:]
    pred_quat = log_to_quat(pred_log_rot)
    
    save_path = os.path.join(args.output_dir, "learned_rotation_forecast_80_20.npz")
    np.savez(save_path, pred_local_rotation=pred_quat, pred_global_trans=pred_trans,
             nodes=nodes, parents=parents, timestamps_future=timestamps[160:])
    torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pt"))
    with open(os.path.join(args.output_dir, "best_config.json"), "w") as f: json.dump(vars(args), f, indent=2)
    plt.figure(); plt.plot(train_losses, label='Train Loss'); plt.yscale('log'); plt.savefig(os.path.join(args.output_dir, "training_curve.png"))
    print(f"\n[!] Success: {save_path}\n[*] Val Rollout MSE: {best_val_err:.6f}")

if __name__ == "__main__":
    main()
