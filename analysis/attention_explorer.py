# attention_explorer.py

import torch
import seaborn as sns
import matplotlib.pyplot as plt
import os
import numpy as np
from src.models.transformer_with_attention import MaskAwareTransformerClassifier
from src.utils.datasets import FlareHDF5Dataset
from src.utils.path_manager import PathManager
from config import TASK_CONFIG, MODEL_CONFIG, DATA_CONFIG, CURRENT_MODEL

def explore_attention(model_path, data_path, sample_index=0, plot_avg_attention=True):
    """
    Explore attention patterns for a given sample.
    
    Args:
        model_path (str): Path to the model checkpoint
        data_path (str): Path to the data file
        sample_index (int): Index of the sample to analyze
        plot_avg_attention (bool): Whether to plot average attention across heads
    """
    # Initialize path manager
    path_manager = PathManager()
    # Create attention_maps directory under the task directory with model type
    save_dir = os.path.join("results", TASK_CONFIG["name"], f"attention_maps_{CURRENT_MODEL.lower()}")
    os.makedirs(save_dir, exist_ok=True)

    # Extract window and fold from model path
    model_name = os.path.basename(model_path)
    # Handle model names like "M+_transformer_model_12h_fold4.pt"
    parts = model_name.split('_')
    model_type = parts[1]  # e.g., "transformer"
    window = parts[3]  # e.g., "12h"
    fold = parts[4].split('.')[0]  # e.g., "fold4"

    # Load model
    model = MaskAwareTransformerClassifier(
        input_dim=MODEL_CONFIG["input_dim"],
        model_dim=MODEL_CONFIG["model_dim"],
        num_heads=MODEL_CONFIG["num_heads"],
        num_layers=MODEL_CONFIG["num_layers"],
        dropout_prob=MODEL_CONFIG["dropout_prob"]
    )
    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    model.eval()

    # Load data
    dataset = FlareHDF5Dataset(data_path, timesteps=DATA_CONFIG["window_map"][window])
    X, mask, y = dataset[sample_index]
    X = X.unsqueeze(0)
    mask = mask.unsqueeze(0)

    # Get attention maps
    with torch.no_grad():
        logits, attn_maps = model(X, mask, return_attention=True)

    # Plot attention patterns
    num_layers = len(attn_maps)
    num_heads = attn_maps[0].shape[1]

    for layer in range(num_layers):
        layer_attn = attn_maps[layer][0]  # [num_heads, T, T]
        
        if plot_avg_attention:
            avg_attn = layer_attn.mean(0).cpu().numpy()
            plt.figure(figsize=(10, 8))
            sns.heatmap(avg_attn, cmap="viridis")
            # Use descriptive window name if available
            window_desc = DATA_CONFIG["window_descriptions"].get(window, window)
            plt.title(f"Mean Attention - {CURRENT_MODEL} {window_desc} {fold} - Layer {layer}")
            plt.xlabel("Key timestep")
            plt.ylabel("Query timestep")
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{window}_{fold}_sample{sample_index}_layer{layer}_mean.png"))
            plt.close()

        for head in range(num_heads):
            head_attn = layer_attn[head].cpu().numpy()
            plt.figure(figsize=(10, 8))
            sns.heatmap(head_attn, cmap="viridis")
            # Use descriptive window name if available
            window_desc = DATA_CONFIG["window_descriptions"].get(window, window)
            plt.title(f"Attention Map - {CURRENT_MODEL} {window_desc} {fold} - Layer {layer}, Head {head}")
            plt.xlabel("Key timestep")
            plt.ylabel("Query timestep")
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{window}_{fold}_sample{sample_index}_layer{layer}_head{head}.png"))
            plt.close()

    print(f"✅ Saved attention maps for {CURRENT_MODEL} {window} {fold} sample {sample_index} to {save_dir}/")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Explore attention patterns in transformer model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data_path", type=str, required=True, help="Path to data file")
    parser.add_argument("--sample_index", type=int, default=0, help="Index of sample to analyze")
    parser.add_argument("--plot_avg", action="store_true", help="Plot average attention across heads")
    args = parser.parse_args()

    explore_attention(
        model_path=args.model_path,
        data_path=args.data_path,
        sample_index=args.sample_index,
        plot_avg_attention=args.plot_avg
    )
