import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from argparse import ArgumentParser
import json

def main():
    parser = ArgumentParser(description="Visualize Hankel DMD node forecast results")
    parser.add_argument("--forecast_npz", type=str, required=True, help="Path to forecast results NPZ")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save plots and frames")
    args = parser.parse_args()

    print(f"[*] Loading forecast data: {args.forecast_npz}")
    data = np.load(args.forecast_npz)
    
    pred_d_nodes = data["pred_d_nodes"] # [T, K, 3]
    gt_d_nodes = data["gt_d_nodes"] # [T, K, 3]
    nodes_rest = data["nodes"] # [K, 3]
    parents = data["parents"] # [K]
    timestamps = data["timestamps_future"] # [T]

    T, K, _ = pred_d_nodes.shape
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "skeleton_overlay_frames"), exist_ok=True)

    # Calculate errors
    diff = gt_d_nodes - pred_d_nodes
    l2_err = np.linalg.norm(diff, axis=-1) # [T, K]
    mean_err_time = np.mean(l2_err, axis=1)
    max_err_time = np.max(l2_err, axis=1)
    mean_err_node = np.mean(l2_err, axis=0)

    # Edge length errors
    def get_edge_lengths(pos):
        child_idx = np.arange(1, K)
        parent_idx = parents[1:]
        return np.linalg.norm(pos[:, child_idx] - pos[:, parent_idx], axis=-1)

    gt_lengths = get_edge_lengths(gt_d_nodes)
    pred_lengths = get_edge_lengths(pred_d_nodes)
    edge_err_time = np.mean(np.abs(gt_lengths - pred_lengths), axis=1)

    print(f"[*] Data loaded successfully. T={T}, K={K}")
    print(f"[*] Mean Node Error: {np.mean(l2_err):.6f}")
    print(f"[*] Max Node Error: {np.max(l2_err):.6f}")
    print(f"[*] Mean Edge Length Error: {np.mean(edge_err_time):.6f}")
    print(f"[*] Worst Node: {np.argmax(mean_err_node)}")
    print(f"[*] Worst Frame: {np.argmax(mean_err_time)}")
    print(f"[*] NaN Count: {np.isnan(pred_d_nodes).sum()}")

    # Plot 1: Error over time
    plt.figure(figsize=(10, 6))
    plt.plot(range(T), mean_err_time, label="Mean Node L2 Error")
    plt.plot(range(T), max_err_time, label="Max Node L2 Error", linestyle='--')
    plt.title("Forecasting Error Over Time")
    plt.xlabel("Forecast Frame Index")
    plt.ylabel("L2 Error (meters)")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(args.output_dir, "error_over_time.png"))
    plt.close()

    # Plot 2: Per-node error
    plt.figure(figsize=(12, 6))
    plt.bar(range(K), mean_err_node)
    plt.title("Mean L2 Error Per Node")
    plt.xlabel("Node Index")
    plt.ylabel("Mean L2 Error")
    plt.grid(axis='y')
    plt.savefig(os.path.join(args.output_dir, "per_node_error.png"))
    plt.close()

    # Plot 3: Edge length error over time
    plt.figure(figsize=(10, 6))
    plt.plot(range(T), edge_err_time, color='green')
    plt.title("Mean Edge Length Error Over Time")
    plt.xlabel("Forecast Frame Index")
    plt.ylabel("Absolute Length Error")
    plt.grid(True)
    plt.savefig(os.path.join(args.output_dir, "edge_length_error_over_time.png"))
    plt.close()

    # Plot 4: Skeleton Overlays
    print("[*] Generating skeleton overlay frames...")
    for t in range(0, T, 5):
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot GT
        gt_pos = gt_d_nodes[t]
        pred_pos = pred_d_nodes[t]
        
        for k in range(1, K):
            p = parents[k]
            ax.plot([gt_pos[k, 0], gt_pos[p, 0]], 
                    [gt_pos[k, 1], gt_pos[p, 1]], 
                    [gt_pos[k, 2], gt_pos[p, 2]], 'g-', alpha=0.5, label='GT' if k==1 else "")
            ax.plot([pred_pos[k, 0], pred_pos[p, 0]], 
                    [pred_pos[k, 1], pred_pos[p, 1]], 
                    [pred_pos[k, 2], pred_pos[p, 2]], 'r--', alpha=0.8, label='Pred' if k==1 else "")
        
        ax.scatter(gt_pos[:, 0], gt_pos[:, 1], gt_pos[:, 2], c='g', s=20)
        ax.scatter(pred_pos[:, 0], pred_pos[:, 1], pred_pos[:, 2], c='r', s=20)
        
        ax.set_title(f"Skeleton Forecast Overlay - Frame {t}")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.legend()
        
        # Set equal aspect ratio
        max_range = np.array([gt_pos[:,0].max()-gt_pos[:,0].min(), 
                              gt_pos[:,1].max()-gt_pos[:,1].min(), 
                              gt_pos[:,2].max()-gt_pos[:,2].min()]).max() / 2.0
        mid_x = (gt_pos[:,0].max()+gt_pos[:,0].min()) * 0.5
        mid_y = (gt_pos[:,1].max()+gt_pos[:,1].min()) * 0.5
        mid_z = (gt_pos[:,2].max()+gt_pos[:,2].min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)

        plt.savefig(os.path.join(args.output_dir, "skeleton_overlay_frames", f"frame_{t:03d}.png"))
        plt.close()

    print(f"\n[!] Success: Diagnostic visualization completed.")
    print(f"    - Plots saved in: {args.output_dir}")
    print(f"    - Skeleton frames saved in: {os.path.join(args.output_dir, 'skeleton_overlay_frames')}")

if __name__ == "__main__":
    main()
