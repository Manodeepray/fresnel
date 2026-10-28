"""3D volumetric visualization of GPT-2 log-probabilities.

Renders a 3D heatmap where:
  X-axis: Sequence position (0 to SEQ_LEN-1)
  Y-axis: Vocabulary index (filtered to top-K or by threshold)
  Z-axis: Datapoint / prompt index

Color/opacity encodes log-probability intensity (blue=low, red=high).
"""

import json

import numpy as np
import plotly.graph_objects as go

import config


def filter_topk(logprobs: np.ndarray, k: int) -> tuple:
    """Filter to top-K most probable tokens per (prompt, position).

    Args:
        logprobs: shape (num_prompts, seq_len, vocab_size)
        k: number of top tokens to keep per position

    Returns:
        coords: (N, 3) array of (prompt_idx, seq_pos, vocab_idx)
        values: (N,) array of log-probabilities
    """
    num_prompts, seq_len, vocab_size = logprobs.shape
    # Get top-K indices per position
    # Shape: (num_prompts, seq_len, k)
    topk_indices = np.argpartition(logprobs, -k, axis=-1)[:, :, -k:]

    coords_list = []
    values_list = []

    for p in range(num_prompts):
        for s in range(seq_len):
            vocab_indices = topk_indices[p, s]
            vals = logprobs[p, s, vocab_indices]
            coords_list.append(
                np.column_stack([
                    np.full(k, p),
                    np.full(k, s),
                    vocab_indices,
                ])
            )
            values_list.append(vals)

    coords = np.vstack(coords_list)
    values = np.concatenate(values_list)
    return coords, values


def filter_threshold(logprobs: np.ndarray, threshold: float) -> tuple:
    """Filter voxels above a log-probability threshold.

    Args:
        logprobs: shape (num_prompts, seq_len, vocab_size)
        threshold: minimum log-probability to include

    Returns:
        coords: (N, 3) array of (prompt_idx, seq_pos, vocab_idx)
        values: (N,) array of log-probabilities
    """
    mask = logprobs > threshold
    prompt_idx, seq_idx, vocab_idx = np.where(mask)
    coords = np.column_stack([prompt_idx, seq_idx, vocab_idx])
    values = logprobs[mask]
    return coords, values


def build_volume_trace(coords: np.ndarray, values: np.ndarray) -> go.Scatter3d:
    """Build a Plotly 3D scatter trace from filtered coordinates and values.

    Uses scatter3d with marker opacity/color to simulate volumetric rendering,
    since go.Volume requires a regular grid and our filtered data is sparse.
    """
    # Normalize values to [0, 1] for color mapping
    vmin, vmax = values.min(), values.max()
    if vmax > vmin:
        normalized = (values - vmin) / (vmax - vmin)
    else:
        normalized = np.ones_like(values)

    # Opacity: low prob → transparent, high prob → opaque
    opacity_values = np.clip(normalized, 0.05, 0.8)

    # Subsample if too many points for browser rendering
    max_points = 500_000
    if len(values) > max_points:
        print(f"Subsampling from {len(values)} to {max_points} points")
        indices = np.random.choice(len(values), max_points, replace=False)
        # Bias toward higher probability points
        probs = normalized / normalized.sum()
        indices = np.random.choice(len(values), max_points, replace=False, p=probs)
        coords = coords[indices]
        values = values[indices]
        normalized = normalized[indices]
        opacity_values = opacity_values[indices]

    trace = go.Scatter3d(
        x=coords[:, 1],  # Sequence position
        y=coords[:, 2],  # Vocabulary index
        z=coords[:, 0],  # Prompt index
        mode="markers",
        marker=dict(
            size=1.5,
            color=values,
            colorscale=[
                [0.0, "rgb(0, 0, 128)"],      # Dark blue (lowest prob)
                [0.25, "rgb(0, 100, 255)"],    # Blue
                [0.5, "rgb(0, 255, 100)"],     # Green
                [0.75, "rgb(255, 200, 0)"],    # Yellow
                [1.0, "rgb(255, 0, 0)"],       # Red (highest prob)
            ],
            opacity=float(np.mean(opacity_values)),
            colorbar=dict(
                title="Log-probability",
                thickness=20,
            ),
        ),
        text=[
            f"Prompt {int(coords[i, 0])}, Pos {int(coords[i, 1])}, "
            f"Vocab {int(coords[i, 2])}, LogP={values[i]:.2f}"
            for i in range(len(values))
        ],
        hoverinfo="text",
    )
    return trace


def main():
    print(f"Loading logprobs from {config.LOGITS_FILE}")
    logprobs = np.load(config.LOGITS_FILE)
    print(f"Loaded shape: {logprobs.shape}")

    # Load metadata for display
    with open(config.METADATA_FILE) as f:
        metadata = json.load(f)

    # Apply filtering
    if config.VIZ_MODE == "topk":
        print(f"Filtering: top-{config.TOP_K} tokens per position")
        coords, values = filter_topk(logprobs, config.TOP_K)
    elif config.VIZ_MODE == "threshold":
        print(f"Filtering: threshold > {config.LOGPROB_THRESHOLD}")
        coords, values = filter_threshold(logprobs, config.LOGPROB_THRESHOLD)
    else:
        raise ValueError(f"Unknown VIZ_MODE: {config.VIZ_MODE}")

    print(f"Filtered to {len(values)} voxels")

    # Build visualization
    trace = build_volume_trace(coords, values)

    fig = go.Figure(data=[trace])

    fig.update_layout(
        title=dict(
            text=(
                f"3D Logit Volume: {metadata['model_name']} on "
                f"{metadata['dataset_name']}<br>"
                f"<sub>{metadata['num_prompts']} prompts, "
                f"seq_len={metadata['seq_len']}, "
                f"mode={config.VIZ_MODE}"
                f"{f', top-K={config.TOP_K}' if config.VIZ_MODE == 'topk' else f', threshold={config.LOGPROB_THRESHOLD}'}"
                f"</sub>"
            ),
        ),
        scene=dict(
            xaxis_title="Sequence Position",
            yaxis_title="Vocabulary Index",
            zaxis_title="Prompt Index",
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.0),
            ),
        ),
        width=1200,
        height=800,
    )

    print(f"Saving interactive HTML to {config.HTML_OUTPUT}")
    fig.write_html(config.HTML_OUTPUT, auto_open=True)
    print("Done. Visualization should open in your browser.")


if __name__ == "__main__":
    main()
