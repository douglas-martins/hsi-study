import numpy as np
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, '..')

from src.constants import LANDCOVER_COLORS, CLASS_NAMES
import matplotlib.patches as mpatches

def create_false_color(data, r_band, g_band, b_band, title):
    """
    Create a normalized false color composite.
    
    Parameters:
    - data: HSI cube (H, W, Bands)
    - r_band, g_band, b_band: Band indices to map to R, G, B
    - title: Plot title

    Returns:
    - rgb: False color composite (H, W, 3)
    - title: Plot title
    """
    # Stack the three bands
    rgb = np.stack([
        data[:, :, r_band],
        data[:, :, g_band],
        data[:, :, b_band]
    ], axis=-1).astype(float)
    
    # Normalize to 0-1 range (per-channel normalization for better contrast)
    for i in range(3):
        channel = rgb[:, :, i]
        p2, p98 = np.percentile(channel, (2, 98))  # Stretch using percentiles
        rgb[:, :, i] = np.clip((channel - p2) / (p98 - p2), 0, 1)
    
    return rgb, title

def compare_band_with_groundtruth(data, labels, band_idx):
    """
    Side-by-side comparison of a spectral band with ground truth.

    Parameters:
    - data: HSI cube (H, W, Bands)
    - labels: Ground truth labels (H, W)
    - band_idx: Index of the band to compare

    Returns:
    - fig: Figure object
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Band image
    band_img = data[:, :, band_idx]
    im1 = axes[0].imshow(band_img, cmap='gray')
    axes[0].set_title(f'Band {band_idx}', fontsize=12)
    axes[0].axis('off')
    plt.colorbar(im1, ax=axes[0], fraction=0.046)
    
    # Ground truth
    im2 = axes[1].imshow(labels, cmap='tab20')
    axes[1].set_title('Ground Truth Classes', fontsize=12)
    axes[1].axis('off')
    
    # Overlay: Band with class boundaries
    axes[2].imshow(band_img, cmap='gray')
    # Create contours from labels
    from scipy import ndimage
    for class_id in range(1, 17):
        mask = (labels == class_id)
        if mask.any():
            # Find edges of each class region
            edges = ndimage.binary_dilation(mask) ^ mask
            axes[2].contour(edges, colors=['red'], linewidths=0.5)
    axes[2].set_title('Band with Class Boundaries', fontsize=12)
    axes[2].axis('off')
    
    plt.tight_layout()
    return fig

def create_publication_map(class_map, title, landcover_cmap, metrics=None, figsize=(10, 10), dpi=300):
    """
    Create a publication-quality classification map.
    
    Parameters:
        class_map: 2D array of class labels
        title: Map title
        landcover_cmap: ListedColormap from matplotlib.colors for land cover classes
        metrics: Dict with 'OA', 'AA', 'Kappa' (optional)
        figsize: Figure size in inches
        dpi: Dots per inch (300+ for print)
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    
    # Display the classification map
    im = ax.imshow(class_map, cmap=landcover_cmap, vmin=0, vmax=16, 
                   interpolation='nearest')
    
    # Remove axis ticks (we don't have coordinates)
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Add title with metrics if provided
    if metrics:
        title_text = f"{title}\nOA: {metrics['OA']:.1f}%, AA: {metrics['AA']:.1f}%, κ: {metrics['Kappa']:.3f}"
    else:
        title_text = title
    
    ax.set_title(title_text, fontsize=12, fontweight='bold', pad=10)
    
    # Create custom legend
    unique_classes = np.unique(class_map)
    legend_elements = []
    
    for class_id in unique_classes:
        if class_id == 0:  # Skip background in legend
            continue
        patch = mpatches.Patch(color=LANDCOVER_COLORS[class_id], 
                               label=CLASS_NAMES[class_id])
        legend_elements.append(patch)
    
    # Place legend outside the plot area
    ax.legend(handles=legend_elements, 
              loc='center left', 
              bbox_to_anchor=(1.02, 0.5),
              fontsize=8,
              frameon=True,
              fancybox=False,
              shadow=False,
              title='Land Cover Classes',
              title_fontsize=9)
    
    plt.tight_layout()
    return fig, ax
