




   

import torch
import transformers
from transformers import AutoModelForCausalLM
from tqdm import tqdm
import argparse
import os
import pandas as pd
from tabulate import tabulate
from argparse import ArgumentParser


if __name__ == "__main__":

    parser = ArgumentParser(
        description="Calculate parameter-level differences between two models"
    )

    parser.add_argument("--model1_path", type=str, required=True)
    parser.add_argument("--model2_path", type=str, required=True)

    # Single output dir, default = "results"
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
        help="Directory where CSV results will be written (default: results)"
    )

    args = parser.parse_args()

    base_model_id = args.model1_path
    merged_model_id = args.model2_path

    # Extract simple model names for file naming
    model1_name = os.path.basename(base_model_id.rstrip("/"))
    model2_name = os.path.basename(merged_model_id.rstrip("/"))

    # Load models
    base_model = AutoModelForCausalLM.from_pretrained(base_model_id)
    merged_model = AutoModelForCausalLM.from_pretrained(merged_model_id)

    base_vocab_size = base_model.get_input_embeddings().weight.shape[0]
    merged_vocab_size = merged_model.get_input_embeddings().weight.shape[0]

    if base_vocab_size != merged_vocab_size:
        
        print(f"Resizing base model vocab from {base_vocab_size} to {merged_vocab_size}")
        base_model.resize_token_embeddings(merged_vocab_size)



    diffs = {}
    base_params = list(base_model.named_parameters())
    
    total=len(base_params)
    del base_params
    
    diffs = {}
    total = sum(1 for _ in base_model.named_parameters())

    for (n1, p1), (n2, p2) in tqdm(
        zip(base_model.named_parameters(), merged_model.named_parameters()),
        desc="Computing ΔW statistics",
        total=total,
        dynamic_ncols=True
    ):
        assert n1 == n2, "Weight Matrix name mismatch!"

        W_base = p1.data
        W_merged = p2.data
        delta = W_merged - W_base   # ΔW

        # ------- Magnitude ------
        l2_norm = torch.norm(delta).item()
        frob_norm = torch.norm(delta, p='fro').item()

        abs_mean = torch.mean(torch.abs(delta)).item()
        update_ratio = (torch.norm(delta) / torch.norm(W_base)).item()

        # ------- Variance -------
        var = torch.var(delta).item()
        std = torch.std(delta).item()

        # ------- Cosine similarity -------
        # 1. Drift: Direction of new weights vs old weights
        cos_sim = torch.nn.functional.cosine_similarity(
            W_base.flatten(), W_merged.flatten(), dim=0
        ).item()
        cos_sim = max(-1.0, min(1.0, cos_sim))

        # 2. Orthogonality: Direction of the UPDATE vs old weights
        # (Crucial for detecting if we are "erasing" knowledge or adding "orthogonal" skills)
        cos_sim_orthogonality = torch.nn.functional.cosine_similarity(
            W_base.flatten(), delta.flatten(), dim=0
        ).item()

        # ------- Circuit/Neuron Spikes (New) -------
        # Detect if specific neurons are taking all the heat (Sparse updates)
        max_neuron_update = None
        spike_ratio = None
        
        if delta.ndim == 2:
            # Calculate L2 norm for each output neuron (row-wise)
            neuron_norms = torch.linalg.norm(delta, dim=1)
            max_neuron_update = neuron_norms.max().item()
            # Ratio of the "spikiest" neuron to the average update
            spike_ratio = max_neuron_update / (neuron_norms.mean().item() + 1e-9)

        # ------- Rank & SVD (Optimized) -------
        delta_rank = None
        spectral_norm = None
        top_singular_values = []

        if delta.ndim == 2:
            # Rank can be slow on massive matrices, keep if essential
            delta_f32 = delta.float()
            delta_rank = torch.linalg.matrix_rank(delta_f32).item()
            # SVD - Optimization: Use svd_lowrank for speed on LLM layers
        
            # q=10 approximates the top 10 singular values efficiently
            U, S, V = torch.svd_lowrank(delta_f32, q=10, niter=2)

            spectral_norm = S[0].item()
            top_singular_values = S[:5].cpu().numpy().tolist()

    
        # Save
        diffs[n1] = {
            "l2_norm": l2_norm,
            "frob_norm": frob_norm,
            "abs_mean": abs_mean,
            "update_ratio": update_ratio,
            "var": var,
            "std": std,
            "cosine_sim": cos_sim,
            "cosine_sim_orthogonality": cos_sim_orthogonality, # Added
            "max_neuron_update": max_neuron_update,            # Added
            "spike_ratio": spike_ratio,                        # Added
            "delta_rank": delta_rank,
            "spectral_norm": spectral_norm,
            "top_singular_values": top_singular_values
        }

    # -----------------------------
    # Build table
    # -----------------------------
    rows = []
    for name, s in diffs.items():
        rows.append([
            name,
            s['l2_norm'],
            s['frob_norm'],
            s['var'],
            s['std'],
            s['abs_mean'],
            s['update_ratio'],
            s['cosine_sim'],
            s['cosine_sim_orthogonality'], # Added
            s['max_neuron_update'],        # Added
            s['spike_ratio'],              # Added
            s['delta_rank'],
            s['spectral_norm'],
            s['top_singular_values']
        ])

    df_full = pd.DataFrame(rows, columns=[
        "parameter", 
        "L2 Norm", "Frob Norm", 
        "Var", "Std", "Abs Mean", 
        "Update/Weight Ratio", 
        "Cos Sim (Drift)", 
        "Cos Sim (Orthogonal)",     # Added
        "Max Neuron Update",        # Added
        "Spike Ratio",              # Added
        "Rank", "Spectral Norm", 
        "Top 5 Singular Values"
    ])

    # -----------------------------
    # Aggregated summary
    # -----------------------------
    # We define the list of scalar metrics we want to average/sum
    metrics_to_agg = [
        "L2 Norm", "Frob Norm", "Var", "Abs Mean", 
        "Update/Weight Ratio", "Cos Sim (Drift)", 
        "Cos Sim (Orthogonal)", "Max Neuron Update", "Spike Ratio"
    ]

    df_agg = pd.DataFrame({
        "metric": metrics_to_agg,
        "mean": [df_full[m].mean() for m in metrics_to_agg],
        "sum":  [df_full[m].sum()  for m in metrics_to_agg],
    })

    # -----------------------------
    # Print nicely
    # -----------------------------
    print("\n=== Per-layer differences ===")
    # Using 'showindex=False' generally looks cleaner for big tables
    print(tabulate(df_full, headers="keys", tablefmt="fancy_grid", showindex=False))

    print("\n=== Aggregated statistics ===")
    print(tabulate(df_agg, headers="keys", tablefmt="fancy_grid", showindex=False))

    # -----------------------------
    # Create output directory
    # -----------------------------
    os.makedirs(args.output_dir, exist_ok=True)

    # -----------------------------
    # Save CSV files
    # -----------------------------
    full_csv_path = os.path.join(
        args.output_dir,
        f"{model1_name}_vs_{model2_name}_full.csv"
    )

    agg_csv_path = os.path.join(
        args.output_dir,
        f"{model1_name}_vs_{model2_name}_aggregated.csv"
    )

    df_full.to_csv(full_csv_path, index=False)
    df_agg.to_csv(agg_csv_path, index=False)

    print(f"\nSaved full per-parameter results -> {full_csv_path}")
    print(f"Saved aggregated results -> {agg_csv_path}")

    
    



