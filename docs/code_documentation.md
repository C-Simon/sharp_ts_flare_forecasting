# Code Documentation

This document provides a comprehensive overview of all Python files in the project, their functionality, and how they interact with each other.

## Main Scripts

### train.py
The main entry point for training and evaluating models. It handles:
- Command line argument parsing
- Model initialization
- Training execution
- Model evaluation
- Results saving

### analysis/main_plot_only.py
A specialized script for generating plots from saved metrics. Features:
- Command line argument parsing for plot customization
- Support for different plot types (training curves, metric curves, boxplots)
- Ensemble metrics visualization
- Model-specific plot generation

### evaluate.py
Handles ensemble model evaluation and metrics computation. Features:
- Ensemble prediction computation using model averaging
- Uncertainty estimation (standard deviation and standard error)
- Per-sample uncertainty tracking
- Individual fold performance tracking
- Comprehensive metrics calculation for ensemble results
- Results saving and visualization
- Integration with metrics manager for consistent evaluation

### analysis/attention_explorer.py
Tool for exploring and visualizing attention patterns in transformer models. Features:
- Attention weight extraction
- Pattern visualization
- Interactive exploration capabilities
- Support for transformer models

### analysis/visualize_attention.py
Specialized script for generating attention visualizations. Features:
- Attention pattern extraction
- Heatmap generation
- Custom visualization options
- Support for transformer models

## Models

### src/models/transformer_with_attention.py
Implementation of the base transformer model. Features:
- Mask-aware transformer architecture
- Positional encoding
- Multi-head attention
- Feed-forward networks
- Binary classification head

### src/models/transformer_with_attention.py (extended)
Extended transformer model with attention visualization capabilities. Features:
- All features from base transformer
- Attention weight extraction
- Custom attention mechanisms
- Enhanced visualization support
- Enhanced classification head with multiple layers
- Sophisticated mask handling
- Learnable positional encoding

## Utils

### src/utils/training.py
Core training functionality. Features:
- Model training loop
- Validation loop
- Learning rate scheduling
- Early stopping
- Cross-validation support
- Metrics tracking

### src/utils/plot_ensemble_metrics.py
Specialized plotting functions for ensemble results. Features:
- Boxplot generation
- Metric visualization
- Custom styling options
- Error bar support
- Uncertainty visualization

### src/utils/plots.py
General plotting utilities. Features:
- Training curve plots
- Metric curve plots
- Custom styling
- Multiple plot types support

### src/utils/datasets.py
Dataset handling and preprocessing. Features:
- HDF5 dataset implementation
- Data loading
- Preprocessing utilities
- Mask handling

### src/utils/metrics_manager.py
Metrics computation and management. Features:
- Metric calculation
- Results aggregation
- Statistical analysis
- Performance tracking
- Ensemble metrics computation
- Metrics summary statistics
- JSON-based metrics storage

### src/utils/metrics.py
Core metrics implementation. Features:
- TSS calculation
- HSS calculation
- F1 score computation
- AUC computation
- Custom metric support

### src/utils/path_manager.py
Path and file management. Features:
- Path construction
- File organization
- Model checkpoint handling
- Results directory management

### src/utils/model_manager.py
Model management utilities. Features:
- Model loading
- Model saving
- State management
- Configuration handling

## Configuration

### config.py
Central configuration file containing:
- Model hyperparameters
- Training settings
- Data configuration
- Output settings
- Device configuration
- Task-specific settings

## Key Features

### Model Architecture
- Transformer-based architecture
- Multi-head attention mechanism
- Learnable positional encoding
- Mask-aware processing
- Enhanced classification head with multiple layers
- Binary classification output

### Training Features
- Learning rate scheduling
- Early stopping
- Cross-validation
- Metrics tracking
- Model checkpointing

### Evaluation Features
- Multiple metric computation
- Ensemble evaluation with uncertainty estimation
- Statistical analysis
- Performance visualization
- Per-sample uncertainty tracking

### Visualization Features
- Training curves
- Metric curves
- Attention patterns
- Ensemble results with uncertainty
- Custom styling options

## Usage Examples

### Training a Model
```python
python train.py --task M+ --model_type transformer
```

### Generating Plots
```python
python analysis/main_plot_only.py --plot_ensemble --metrics TSS HSS F1
```

### Evaluating Ensemble
```python
python evaluate.py --task M+ --model_type transformer
```

### Visualizing Attention
```python
python analysis/visualize_attention.py --model_path path/to/model --data_path path/to/data
```

## Dependencies
- PyTorch
- NumPy
- Matplotlib
- tqdm
- h5py

## File Structure
```
project/
├── train.py
├── evaluate.py
├── config.py
├── analysis/
│   ├── main_plot_only.py
│   ├── attention_explorer.py
│   ├── visualize_attention.py
│   └── ...
├── src/
│   ├── models/
│   │   └── transformer_with_attention.py
│   └── utils/
│       ├── training.py
│       ├── plot_ensemble_metrics.py
│       ├── plots.py
│       ├── datasets.py
│       ├── metrics_manager.py
│       ├── metrics.py
│       ├── path_manager.py
│       └── model_manager.py
└── data/
    └── ...
```

## Best Practices
1. Always use the path manager for file operations
2. Use the metrics manager for consistent metric computation
3. Follow the configuration structure for model parameters
4. Use the provided visualization tools for consistent plots
5. Implement proper error handling and logging
6. Follow the established naming conventions
7. Document any new features or modifications

## Planned Features

### Model Architecture
- LSTM model support for comparison with transformer
- Additional attention mechanisms
- More sophisticated ensemble methods

### Training Features
- Advanced hyperparameter optimization
- More learning rate schedulers
- Additional regularization techniques

### Evaluation Features
- More advanced uncertainty estimation methods
- Additional ensemble strategies
- More comprehensive model interpretability tools

### Visualization Features
- Interactive attention visualization
- More detailed uncertainty visualization
- Advanced ensemble result analysis tools

## Attention Visualization Tools

### 1. Attention Explorer (`analysis/attention_explorer.py`)

The Attention Explorer is a tool for analyzing and visualizing attention patterns in transformer models. It provides comprehensive visualization of attention maps across different layers and heads.

#### Key Features:
- Generates attention maps for all layers and heads in the transformer model
- Option to plot average attention across heads
- Saves visualizations in a structured directory format
- Support for transformer models

#### Usage:
```bash
python analysis/attention_explorer.py --model_path results/M+/models/M+_transformer_model_12h_fold4.pt --data_path data/M+_flare_test.h5 --sample_index 0 --plot_avg
```

#### Parameters:
- `--model_path`: Path to the model checkpoint (required)
- `--data_path`: Path to the data file (required)
- `--sample_index`: Index of the sample to analyze (default: 0)
- `--plot_avg`: Flag to plot average attention across heads

#### Output:
- Creates a directory structure: `results/M+/attention_maps_transformer/`
- Saves individual attention maps for each layer and head
- If `--plot_avg` is used, saves average attention maps for each layer
- Filenames include window size, fold number, and sample index

### 2. Attention Visualizer (`analysis/visualize_attention.py`)

The Attention Visualizer provides detailed analysis of attention patterns and their relationship with input features. It offers three types of visualizations for a deeper understanding of the model's attention mechanisms.

#### Key Features:
- Attention map visualization for specific layer and head
- Input features overlaid with attention patterns
- Attention-weighted input feature analysis
- Support for different model architectures

#### Usage:
```bash
python analysis/visualize_attention.py --model_path results/M+/models/M+_transformer_model_12h_fold4.pt --data_path data/M+_flare_test.h5 --sample_index 45 --layer_index 0 --head_index 0
```

#### Parameters:
- `--model_path`: Path to the model checkpoint (required)
- `--data_path`: Path to the data file (required)
- `--sample_index`: Index of the sample to analyze (default: 45)
- `--layer_index`: Index of transformer layer to visualize (default: 0)
- `--head_index`: Index of attention head to visualize (default: 0)

#### Output:
- Creates a directory structure: `results/M+/attention_maps_transformer/`
- Generates three types of plots:
  1. Attention map heatmap
  2. Input features vs. attention comparison
  3. Attention-weighted input features
- Filenames include window size, fold number, layer index, head index, and sample index

#### Visualization Types:

1. **Attention Map Heatmap**
   - Shows attention weights between query and key timesteps
   - Color intensity indicates attention strength
   - Includes layer and head information in the title

2. **Input Features vs. Attention**
   - Two-panel plot showing:
     - Attention map heatmap
     - Input features over time (up to 4 features)
   - Helps understand how attention relates to input patterns

3. **Attention-Weighted Input Features**
   - Shows how attention weights affect input features
   - Plots the top 4 most important features
   - Demonstrates the impact of attention on feature importance

#### Best Practices:
1. Start with `analysis/attention_explorer.py` for a broad overview of attention patterns
2. Use `analysis/visualize_attention.py` for detailed analysis of specific layers/heads
3. Compare attention patterns across different samples to identify consistent patterns
4. Use the `--plot_avg` flag in `analysis/attention_explorer.py` to identify dominant attention patterns
5. Analyze attention-weighted features to understand feature importance

#### Example Analysis Workflow:
1. Run `analysis/attention_explorer.py` with `--plot_avg` to identify interesting layers
    e.g. python analysis/attention_explorer.py --model_path results/M+/models/M+_transformer_model_24h_fold0.pt --data_path data/M+_flare_test.h5 --sample_index 0 --plot_avg
2. Use `analysis/visualize_attention.py` to analyze specific layers/heads in detail
    e.g. python analysis/visualize_attention.py --model_path results/M+/models/M+_transformer_model_12h_fold4.pt --data_path data/M+_flare_test.h5 --sample_index 3 --layer_index 0 --head_index 0 --features "TOTUSJH" "TOTBSQ" "TOTPOT" "TOTUSJZ" 
3. Compare attention patterns across different samples
4. Analyze attention-weighted features to understand model behavior

## Interpreting Attention Visualizations

### Understanding Attention Maps

1. **Basic Attention Map Interpretation**
   - The x-axis represents the "key" timesteps (what the model is attending to)
   - The y-axis represents the "query" timesteps (what is doing the attending)
   - Color intensity indicates the strength of attention:
     - Brighter colors (yellow/white) = stronger attention
     - Darker colors (blue/purple) = weaker attention
   - A bright spot at position (i,j) means timestep i is strongly attending to timestep j

2. **Patterns to Look For**
   - **Diagonal Patterns**: Indicate the model is focusing on nearby timesteps
   - **Vertical Stripes**: Show the model is consistently attending to specific key timesteps
   - **Horizontal Stripes**: Indicate certain query timesteps are attending broadly
   - **Block Patterns**: Suggest the model is grouping related timesteps together

### Interpreting Input Features vs. Attention

1. **Two-Panel Plot Analysis**
   - **Top Panel (Attention Map)**:
     - Look for strong attention regions
     - Note which timesteps are receiving the most attention
   - **Bottom Panel (Input Features)**:
     - Compare feature values with attention patterns
     - Look for correlations between feature spikes and attention intensity
     - Identify which features are most active during high-attention periods

2. **Key Insights**
   - If attention peaks align with feature spikes, the model is likely focusing on significant changes
   - If attention is spread across multiple timesteps, the model might be considering longer-term patterns
   - If attention is concentrated on specific features, those features might be particularly important for the prediction

### Understanding Attention-Weighted Features

1. **Weighted Feature Analysis**
   - The plot shows how attention affects the importance of different features
   - Higher values indicate features that the model considers more important
   - The weighting shows how the model combines temporal attention with feature importance

2. **Interpreting the Results**
   - **Steep Slopes**: Indicate rapid changes in feature importance
   - **Plateaus**: Show periods of consistent feature importance
   - **Peaks**: Highlight moments when features become particularly significant
   - **Feature Ranking**: The top 4 features shown are the most important according to the model

### Practical Interpretation Guide

1. **For Flare Prediction**:
   - Look for attention patterns that align with known flare precursors
   - Identify which features receive the most attention before flare events
   - Check if attention patterns differ between successful and failed predictions

2. **For Model Understanding**:
   - **Consistent Patterns**: If similar attention patterns appear across samples, the model has learned stable relationships
   - **Variable Patterns**: If attention varies significantly, the model might be adapting to different situations
   - **Feature Importance**: The attention-weighted features show which inputs the model relies on most

3. **For Model Improvement**:
   - If attention is scattered or unfocused, consider:
     - Reducing model complexity
     - Adjusting the attention mechanism
     - Reviewing feature selection
   - If attention is too concentrated, consider:
     - Increasing model capacity
     - Adding regularization
     - Reviewing data preprocessing

### Common Patterns and Their Meaning

1. **Local Attention**
   - Pattern: Strong diagonal elements
   - Meaning: Model focuses on recent history
   - Use Case: Good for capturing immediate changes

2. **Global Attention**
   - Pattern: Broad, distributed attention
   - Meaning: Model considers long-term patterns
   - Use Case: Good for identifying gradual changes

3. **Selective Attention**
   - Pattern: Concentrated bright spots
   - Meaning: Model focuses on specific key timesteps
   - Use Case: Good for identifying critical moments

4. **Multi-scale Attention**
   - Pattern: Mix of local and global patterns
   - Meaning: Model considers both short and long-term patterns
   - Use Case: Good for complex temporal relationships

### Tips for Effective Analysis

1. **Start Broad, Then Focus**
   - Begin with `analysis/attention_explorer.py` to get an overview
   - Use `analysis/visualize_attention.py` to dive into interesting patterns
   - Compare patterns across different samples and models

2. **Look for Consistency**
   - Check if attention patterns are consistent across similar samples
   - Verify if the model attends to the same features in similar situations
   - Compare patterns between successful and failed predictions

3. **Consider the Context**
   - Relate attention patterns to known physical processes
   - Compare with domain knowledge about flare prediction
   - Look for patterns that align with scientific understanding

4. **Use Multiple Views**
   - Combine different visualization types for a complete picture
   - Compare attention patterns with raw feature values
   - Consider both individual heads and average attention 