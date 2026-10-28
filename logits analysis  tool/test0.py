"""
Complete Volumetric Thermal Analysis with Interactive 3D Isosurfaces
Combines:
- Interactive Plotly 3D volumetric isosurfaces (translucent layers)
- 2D matplotlib heatmaps and analysis plots
- Statistical summaries

For Language Model Probability Distributions
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from scipy import ndimage
import plotly.graph_objects as go

# Configuration
VOCAB_SIZE = 1000
MAX_LENGTH = 12
NUM_DATAPOINTS = 50
TOP_K_VOCAB = 100

def simulate_probability_distributions(num_texts, max_length, vocab_size):
    """Simulate probability distributions"""
    print(f"Simulating probability distributions for {num_texts} datapoints...")
    
    all_probs = []
    
    for idx in range(num_texts):
        seq_len = np.random.randint(max_length - 4, max_length + 1)
        probs = np.zeros((seq_len, vocab_size))
        
        for pos in range(seq_len):
            concentration = max(3, 15 - pos)
            alpha = np.ones(vocab_size) * 0.1
            dominant_indices = np.random.choice(vocab_size, size=concentration, replace=False)
            alpha[dominant_indices] += np.random.exponential(2, size=concentration)
            prob_dist = np.random.dirichlet(alpha)
            probs[pos] = prob_dist
        
        all_probs.append(probs)
        
        if (idx + 1) % 10 == 0:
            print(f"  Generated {idx+1}/{num_texts} datapoints...")
    
    print(f"  ✓ Complete: {num_texts} datapoints generated")
    return all_probs

def select_top_k_vocab(all_probs, k=100):
    """Select top K vocabulary items"""
    vocab_size = all_probs[0].shape[1]
    max_probs_per_vocab = np.zeros(vocab_size)
    
    for probs in all_probs:
        max_probs_per_vocab = np.maximum(max_probs_per_vocab, probs.max(axis=0))
    
    top_k_indices = np.argsort(max_probs_per_vocab)[-k:][::-1]
    return top_k_indices

def create_2d_analysis_plots(thermal_volume, num_datapoints):
    """Create 2D analysis plots (matplotlib)"""
    print("\nCreating 2D analysis plots...")
    
    fig = plt.figure(figsize=(22, 13))
    
    # Create thermal colormap
    colors = ['#000033', '#0000FF', '#00FFFF', '#FFFF00', '#FF6600', '#FF0000', '#FFFFFF']
    n_bins = 256
    thermal_cmap = LinearSegmentedColormap.from_list('thermal', colors, N=n_bins)
    
    # 1. Heatmap: Datapoint vs Sequence Position (averaged over vocabulary)
    ax1 = plt.subplot(2, 3, 1)
    avg_over_vocab = thermal_volume.mean(axis=2)
    im1 = ax1.imshow(avg_over_vocab, aspect='auto', cmap=thermal_cmap, 
                     interpolation='bilinear', origin='lower')
    ax1.set_xlabel('Sequence Position', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Datapoint Index', fontsize=12, fontweight='bold')
    ax1.set_title('Probability Heat: Datapoint × Sequence\n(Averaged over Vocabulary)', 
                  fontsize=13, fontweight='bold')
    cbar1 = plt.colorbar(im1, ax=ax1, label='Mean Probability')
    ax1.grid(False)
    
    # 2. Heatmap: Datapoint vs Vocabulary Dimension (averaged over sequence)
    ax2 = plt.subplot(2, 3, 2)
    avg_over_seq = thermal_volume.mean(axis=1)
    im2 = ax2.imshow(avg_over_seq, aspect='auto', cmap=thermal_cmap, 
                     interpolation='bilinear', origin='lower')
    ax2.set_xlabel('Vocabulary Dimension (Top-K)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Datapoint Index', fontsize=12, fontweight='bold')
    ax2.set_title('Probability Heat: Datapoint × Vocabulary\n(Averaged over Sequence)', 
                  fontsize=13, fontweight='bold')
    cbar2 = plt.colorbar(im2, ax=ax2, label='Mean Probability')
    ax2.grid(False)
    
    # 3. Heatmap: Sequence Position vs Vocabulary Dimension (averaged over datapoints)
    ax3 = plt.subplot(2, 3, 3)
    avg_over_datapoints = thermal_volume.mean(axis=0)
    im3 = ax3.imshow(avg_over_datapoints.T, aspect='auto', cmap=thermal_cmap, 
                     interpolation='bilinear', origin='lower')
    ax3.set_xlabel('Sequence Position', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Vocabulary Dimension (Top-K)', fontsize=12, fontweight='bold')
    ax3.set_title('Probability Heat: Sequence × Vocabulary\n(Averaged over Datapoints)', 
                  fontsize=13, fontweight='bold')
    cbar3 = plt.colorbar(im3, ax=ax3, label='Mean Probability')
    ax3.grid(False)
    
    # 4. 3D Scatter Preview (matplotlib placeholder for Plotly)
    ax4 = plt.subplot(2, 3, 4)
    ax4.text(0.5, 0.5, 
             '3D Interactive Volume\n\n→ See HTML file ←\n\nTranslucent Isosurfaces\nFully Interactive\nRotate & Zoom',
             ha='center', va='center', fontsize=16, fontweight='bold',
             bbox=dict(boxstyle='round,pad=1', facecolor='#1a1a1a', edgecolor='#00FFFF', linewidth=3))
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.axis('off')
    ax4.set_facecolor('#000000')
    
    # 5. Probability Distribution Histogram
    ax5 = plt.subplot(2, 3, 5)
    flat_probs = thermal_volume.flatten()
    flat_probs = flat_probs[flat_probs > 0]
    
    hist, bins, _ = ax5.hist(flat_probs, bins=100, color='steelblue', 
                             edgecolor='black', alpha=0.7, density=True)
    
    ax5.set_yscale('log')
    ax5.set_xlabel('Probability Value', fontsize=12, fontweight='bold')
    ax5.set_ylabel('Density (log scale)', fontsize=12, fontweight='bold')
    ax5.set_title('Probability Distribution\n(Full Volume Histogram)', 
                  fontsize=13, fontweight='bold')
    ax5.grid(True, alpha=0.3, linestyle='--')
    
    stats_text = f'Mean: {thermal_volume.mean():.6f}\n'
    stats_text += f'Median: {np.median(thermal_volume):.6f}\n'
    stats_text += f'Max: {thermal_volume.max():.6f}\n'
    stats_text += f'Std: {thermal_volume.std():.6f}'
    ax5.text(0.65, 0.95, stats_text, transform=ax5.transAxes,
             fontsize=9, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 6. Temporal Evolution of Probability Variance
    ax6 = plt.subplot(2, 3, 6)
    
    variance_seq = thermal_volume.var(axis=0).mean(axis=1)
    variance_vocab = thermal_volume.var(axis=0).mean(axis=0)
    
    ax6_twin = ax6.twinx()
    
    line1 = ax6.plot(variance_seq, marker='o', linewidth=2.5, markersize=6, 
                     color='#FF6B35', label='Sequence Variance', alpha=0.8)
    ax6.set_xlabel('Sequence Position', fontsize=12, fontweight='bold')
    ax6.set_ylabel('Probability Variance (Sequence)', fontsize=11, fontweight='bold', color='#FF6B35')
    ax6.tick_params(axis='y', labelcolor='#FF6B35')
    ax6.grid(True, alpha=0.3, linestyle='--')
    
    vocab_sample = np.linspace(0, len(variance_vocab)-1, min(len(variance_vocab), 50)).astype(int)
    line2 = ax6_twin.plot(vocab_sample, variance_vocab[vocab_sample], 
                         marker='s', linewidth=2, markersize=5, 
                         color='#004E89', label='Vocabulary Variance', alpha=0.7)
    ax6_twin.set_ylabel('Probability Variance (Vocabulary)', fontsize=11, fontweight='bold', color='#004E89')
    ax6_twin.tick_params(axis='y', labelcolor='#004E89')
    
    ax6.set_title('Probability Variance Analysis\n(Across Datapoints)', 
                  fontsize=13, fontweight='bold')
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax6.legend(lines, labels, loc='upper right', fontsize=9, framealpha=0.9)
    
    plt.suptitle('2D Thermal Analysis: Probability Distribution Projections', 
                 fontsize=17, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    return fig

def create_interactive_3d_volume(thermal_volume):
    """Create interactive 3D volumetric isosurface (Plotly)"""
    print("\nCreating interactive 3D volumetric isosurface...")
    
    # Smooth the volume
    print("  Applying Gaussian smoothing...")
    smoothed_volume = ndimage.gaussian_filter(thermal_volume, sigma=1.2)
    vol_normalized = smoothed_volume / (smoothed_volume.max() + 1e-10)
    
    # Create coordinate grids
    shape = vol_normalized.shape
    X, Y, Z = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    
    print(f"  Volume shape: {vol_normalized.shape}")
    print(f"  Creating translucent isosurface layers...")
    
    # Create the main visualization - translucent layers (the one that works!)
    fig = go.Figure(data=go.Volume(
        x=X.flatten(),
        y=Y.flatten(),
        z=Z.flatten(),
        value=vol_normalized.flatten(),
        isomin=0.2,
        isomax=0.8,
        opacity=0.1,          # Translucent
        surface_count=40,     # Many layers
        colorscale='Viridis',
        colorbar=dict(
            title="Probability<br>Intensity",
            x=1.0,
            thickness=25,
            len=0.8
        ),
        caps=dict(x_show=False, y_show=False, z_show=False),
    ))
    
    fig.update_layout(
        title={
            'text': "3D Volumetric Probability Distribution<br><sub>Interactive Translucent Isosurfaces - Drag to rotate, scroll to zoom</sub>",
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 20, 'family': 'Arial Black'}
        },
        scene=dict(
            xaxis=dict(title='Datapoint Index', backgroundcolor='#0a0a0a', gridcolor='#333333'),
            yaxis=dict(title='Sequence Position', backgroundcolor='#0a0a0a', gridcolor='#333333'),
            zaxis=dict(title='Vocabulary Dimension', backgroundcolor='#0a0a0a', gridcolor='#333333'),
            bgcolor='#000000',
            camera=dict(
                eye=dict(x=1.3, y=1.3, z=1.4)
            )
        ),
        width=1600,
        height=1000,
        paper_bgcolor='#1a1a1a',
        font=dict(color='white', size=13)
    )
    
    return fig

def print_statistics(thermal_volume, num_datapoints):
    """Print statistical summary"""
    print("\n" + "="*80)
    print("VOLUMETRIC THERMAL ANALYSIS STATISTICS")
    print("="*80)
    print(f"Volume Shape: {thermal_volume.shape}")
    print(f"  - Datapoints: {thermal_volume.shape[0]}")
    print(f"  - Sequence Positions: {thermal_volume.shape[1]}")
    print(f"  - Vocabulary Dimensions: {thermal_volume.shape[2]}")
    print(f"  - Total Elements: {thermal_volume.size:,}")
    
    print(f"\nGlobal Probability Statistics:")
    print(f"  - Mean:             {thermal_volume.mean():.8f}")
    print(f"  - Std:              {thermal_volume.std():.8f}")
    print(f"  - Min:              {thermal_volume.min():.8f}")
    print(f"  - Max:              {thermal_volume.max():.8f}")
    print(f"  - Median:           {np.median(thermal_volume):.8f}")
    print(f"  - 75th Percentile:  {np.percentile(thermal_volume, 75):.8f}")
    print(f"  - 90th Percentile:  {np.percentile(thermal_volume, 90):.8f}")
    print(f"  - 95th Percentile:  {np.percentile(thermal_volume, 95):.8f}")
    print(f"  - 99th Percentile:  {np.percentile(thermal_volume, 99):.8f}")
    
    # Dimensionwise statistics
    print(f"\nDimension-wise Statistics:")
    
    datapoint_means = thermal_volume.mean(axis=(1, 2))
    print(f"  Datapoint Dimension:")
    print(f"    - Mean of means:  {datapoint_means.mean():.8f}")
    print(f"    - Std of means:   {datapoint_means.std():.8f}")
    print(f"    - Min mean:       {datapoint_means.min():.8f}")
    print(f"    - Max mean:       {datapoint_means.max():.8f}")
    
    seq_means = thermal_volume.mean(axis=(0, 2))
    print(f"  Sequence Position Dimension:")
    print(f"    - Mean of means:  {seq_means.mean():.8f}")
    print(f"    - Std of means:   {seq_means.std():.8f}")
    print(f"    - Min mean:       {seq_means.min():.8f}")
    print(f"    - Max mean:       {seq_means.max():.8f}")
    
    vocab_means = thermal_volume.mean(axis=(0, 1))
    print(f"  Vocabulary Dimension:")
    print(f"    - Mean of means:  {vocab_means.mean():.8f}")
    print(f"    - Std of means:   {vocab_means.std():.8f}")
    print(f"    - Min mean:       {vocab_means.min():.8f}")
    print(f"    - Max mean:       {vocab_means.max():.8f}")
    
    # Sparsity analysis
    non_zero = np.count_nonzero(thermal_volume)
    sparsity = 1 - (non_zero / thermal_volume.size)
    print(f"\nSparsity Analysis:")
    print(f"  - Non-zero elements: {non_zero:,}")
    print(f"  - Zero elements:     {thermal_volume.size - non_zero:,}")
    print(f"  - Sparsity:          {sparsity:.2%}")
    
    print("="*80)

def main():
    """Main execution"""
    print("="*80)
    print("COMPLETE VOLUMETRIC THERMAL ANALYSIS")
    print("3D Interactive Isosurfaces + 2D Analysis Plots")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  - Vocabulary Size:        {VOCAB_SIZE:,}")
    print(f"  - Max Sequence Length:    {MAX_LENGTH}")
    print(f"  - Number of Datapoints:   {NUM_DATAPOINTS:,}")
    print(f"  - Top-K Vocabulary:       {TOP_K_VOCAB}")
    
    # Simulate probability distributions
    all_probs = simulate_probability_distributions(NUM_DATAPOINTS, MAX_LENGTH, VOCAB_SIZE)
    
    # Select top-k vocabulary for visualization
    top_k_indices = select_top_k_vocab(all_probs, k=TOP_K_VOCAB)
    print(f"\n✓ Selected top {TOP_K_VOCAB} vocabulary items")
    
    # Create thermal volume
    print("\nBuilding probability volume...")
    max_seq_len = max(p.shape[0] for p in all_probs)
    thermal_volume = np.zeros((NUM_DATAPOINTS, max_seq_len, TOP_K_VOCAB))
    
    for i, probs in enumerate(all_probs):
        seq_len = probs.shape[0]
        selected_probs = probs[:, top_k_indices]
        thermal_volume[i, :seq_len, :] = selected_probs
    
    print(f"  ✓ Volume shape: {thermal_volume.shape}")
    
    # Print statistics
    print_statistics(thermal_volume, NUM_DATAPOINTS)
    
    # Create 2D analysis plots (matplotlib)
    fig_2d = create_2d_analysis_plots(thermal_volume, NUM_DATAPOINTS)
    matplotlib_path = 'complete_analysis_2d.png'
    plt.savefig(matplotlib_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"\n✓ 2D analysis plots saved: {matplotlib_path}")
    plt.close()
    
    # Create 3D interactive volume (Plotly)
    fig_3d = create_interactive_3d_volume(thermal_volume)
    plotly_path = 'complete_analysis_3d.html'
    fig_3d.write_html(plotly_path)
    print(f"✓ 3D interactive volume saved: {plotly_path}")
    
    print("\n" + "="*80)
    print("✅ COMPLETE ANALYSIS GENERATED!")
    print("="*80)
    print("\nOutput Files:")
    print(f"  1. {matplotlib_path}")
    print("     → 6 panel 2D analysis (heatmaps, histogram, variance)")
    print(f"  2. {plotly_path}")
    print("     → Interactive 3D volumetric isosurfaces (translucent)")
    print("\nVisualization Components:")
    print("  2D Analysis (matplotlib):")
    print("    • Datapoint × Sequence thermal map")
    print("    • Datapoint × Vocabulary thermal map")
    print("    • Sequence × Vocabulary thermal map")
    print("    • Probability distribution histogram")
    print("    • Variance evolution analysis")
    print("  3D Volume (Plotly HTML):")
    print("    • 40 translucent isosurface layers")
    print("    • Fully interactive (rotate, zoom, pan)")
    print("    • Viridis colormap")
    print("    • Dark theme")
    print("="*80)

if __name__ == "__main__":
    main()

