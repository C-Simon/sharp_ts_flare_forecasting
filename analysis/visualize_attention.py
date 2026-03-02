# visualize_attention.py

import json
import torch
import seaborn as sns
import matplotlib.pyplot as plt
import os
import h5py
import numpy as np
from src.models.transformer_with_attention import MaskAwareTransformerClassifier
from src.utils.datasets import FlareHDF5Dataset
from src.utils.path_manager import PathManager
from config import TASK_CONFIG, MODEL_CONFIG, DATA_CONFIG, CURRENT_MODEL

def plot_input_vs_attention(sample_input, attention_matrix, feature_names, selected_features=None, sample_index=0, save_path=None, model_info=""):
    """
    Plot attention map alongside input features.
    
    Args:
        sample_input (np.ndarray): Input features [timesteps, features]
        attention_matrix (np.ndarray): Attention weights [timesteps, timesteps]
        feature_names (list): Names of input features
        selected_features (list): List of feature names to plot (if None, plots first 4 features)
        sample_index (int): Index of the sample being analyzed
        save_path (str): Path to save the plot
        model_info (str): Information about the model (type, window, fold)
    """
    timesteps = sample_input.shape[0]
    fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Plot attention map
    sns.heatmap(attention_matrix, cmap="viridis", ax=axs[0])
    axs[0].set_title(f"Attention Map - {model_info}")
    axs[0].set_ylabel("Query timestep")

    # Plot input features
    if selected_features:
        # Get indices of selected features
        feature_indices = [i for i, name in enumerate(feature_names) if name in selected_features]
        if not feature_indices:
            print(f"Warning: None of the selected features {selected_features} found in available features")
            feature_indices = list(range(min(4, sample_input.shape[1])))
    else:
        feature_indices = list(range(min(4, sample_input.shape[1])))

    for i in feature_indices:
        axs[1].plot(range(timesteps), sample_input[:, i], label=feature_names[i])
    axs[1].set_title("Input Features Over Time")
    axs[1].set_xlabel("Timestep")
    axs[1].set_ylabel("Feature Value")
    axs[1].legend(loc="upper right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close()

def plot_attention_weighted_inputs(X_sample, attn_map, feature_names, selected_features=None, save_path=None, model_info=""):
    """
    Plot attention-weighted input features.
    
    Args:
        X_sample (np.ndarray): Input features [timesteps, features]
        attn_map (np.ndarray): Attention weights [timesteps, timesteps]
        feature_names (list): Names of input features
        selected_features (list): List of feature names to plot (if None, plots top 4 weighted features)
        save_path (str): Path to save the plot
        model_info (str): Information about the model (type, window, fold)
    """
    avg_attn = attn_map.mean(axis=0)  # mean over query dim
    weighted_input = (X_sample.T * avg_attn).T
    
    if selected_features:
        # Get indices of selected features
        feature_indices = [i for i, name in enumerate(feature_names) if name in selected_features]
        if not feature_indices:
            print(f"Warning: None of the selected features {selected_features} found in available features")
            mean_importance = weighted_input.mean(axis=0)
            feature_indices = np.argsort(mean_importance)[-4:]
    else:
        mean_importance = weighted_input.mean(axis=0)
        feature_indices = np.argsort(mean_importance)[-4:]

    plt.figure(figsize=(10, 5))
    for i in feature_indices:
        plt.plot(weighted_input[:, i], label=feature_names[i])
    plt.title(f"Attention-Weighted Input Features - {model_info}")
    plt.xlabel("Timestep")
    plt.ylabel("Weighted Value")
    plt.legend()
    if save_path:
        plt.savefig(save_path)
    plt.close()

def visualize_attention(model_path, data_path, sample_index=45, layer_index=0, head_index=0, selected_features=None):
    """
    Visualize attention patterns and their relationship with input features.
    
    Args:
        model_path (str): Path to the model checkpoint
        data_path (str): Path to the data file
        sample_index (int): Index of the sample to analyze
        layer_index (int): Index of the transformer layer to visualize
        head_index (int): Index of the attention head to visualize
        selected_features (list): List of feature names to plot (if None, uses default selection)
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
    # Use descriptive window name if available
    window_desc = DATA_CONFIG["window_descriptions"].get(window, window)
    model_info = f"{CURRENT_MODEL} {window_desc} {fold}"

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

    # Load dataset and feature names
    with h5py.File(data_path, "r") as hf:
        feature_names = hf.attrs["feature_names"].split(",")
        X_data = hf["X"][:]
        Y_data = hf["Y"][:].astype(str)
        mask_data = ~np.isnan(X_data)

    # Prepare sample
    timesteps = DATA_CONFIG["window_map"][window]
    X_sample = torch.tensor(X_data[sample_index][-timesteps:]).unsqueeze(0).float()
    mask_sample = torch.tensor(mask_data[sample_index][-timesteps:]).unsqueeze(0).float()

    # Get attention maps
    with torch.no_grad():
        logits, attn_maps = model(X_sample, mask_sample, return_attention=True)

    # Extract attention for specified layer and head
    attn = attn_maps[layer_index][0, head_index].cpu().numpy()

    # Plot attention map
    plt.figure(figsize=(10, 8))
    sns.heatmap(attn, cmap="viridis")
    plt.title(f"Attention Map - {model_info} - Layer {layer_index}, Head {head_index}")
    plt.xlabel("Key timestep")
    plt.ylabel("Query timestep")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{window}_{fold}_attention_map_layer{layer_index}_head{head_index}_sample{sample_index}.png"))
    plt.close()

    # Plot attention overlaid with input features
    plot_input_vs_attention(
        sample_input=X_sample[0].cpu().numpy(),
        attention_matrix=attn,
        feature_names=feature_names,
        selected_features=selected_features,
        sample_index=sample_index,
        save_path=os.path.join(save_dir, f"{window}_{fold}_input_vs_attention_sample{sample_index}.png"),
        model_info=model_info
    )

    # Plot attention-weighted input features
    plot_attention_weighted_inputs(
        X_sample[0].cpu().numpy(),
        attn,
        feature_names,
        selected_features=selected_features,
        save_path=os.path.join(save_dir, f"{window}_{fold}_attention_weighted_inputs_sample{sample_index}.png"),
        model_info=model_info
    )

    print(f"✅ Saved attention and input comparison for {model_info} sample {sample_index} to {save_dir}/")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Visualize attention patterns in transformer model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data_path", type=str, required=True, help="Path to data file")
    parser.add_argument("--sample_index", type=int, default=45, help="Index of sample to analyze")
    parser.add_argument("--layer_index", type=int, default=0, help="Index of transformer layer to visualize")
    parser.add_argument("--head_index", type=int, default=0, help="Index of attention head to visualize")
    parser.add_argument("--features", type=str, nargs="+", help="List of feature names to visualize (if not specified, uses default selection)")
    args = parser.parse_args()

    visualize_attention(
        model_path=args.model_path,
        data_path=args.data_path,
        sample_index=args.sample_index,
        layer_index=args.layer_index,
        head_index=args.head_index,
        selected_features=args.features
    )
