import numpy as np

def pad_with_zeros(X, margin=2):
    """
    Pad the image with zeros on all sides.
    This allows us to extract patches even for pixels near the edges.
    """
    newX = np.zeros((X.shape[0] + 2 * margin, X.shape[1] + 2 * margin, X.shape[2]))
    newX[margin:X.shape[0] + margin, margin:X.shape[1] + margin, :] = X
    return newX

def create_image_cube(X, y, windowSize=5, removeZeroLabels=True):
    """
    Extract 3D patches (cubes) around each labeled pixel.
    
    Parameters:
        X: 3D array (H, W, bands)
        y: 2D array (H, W) with class labels
        windowSize: size of the spatial patch (e.g., 5 → 5×5 patch, 19 → 19×19 patch)
        removeZeroLabels: if True, skip background pixels
    
    Returns:
        patches: 4D array (n_samples, windowSize, windowSize, bands)
        labels: 1D array (n_samples,) with class labels
    """
    margin = int((windowSize - 1) / 2)
    zeroPaddedX = pad_with_zeros(X, margin=margin)
    
    patchesData = []
    patchesLabels = []
    
    for r in range(margin, zeroPaddedX.shape[0] - margin):
        for c in range(margin, zeroPaddedX.shape[1] - margin):
            # Get the label for this center pixel (adjust for padding offset)
            label = y[r - margin, c - margin]
            
            # Skip background if requested
            if removeZeroLabels and label == 0:
                continue
            
            # Extract the patch
            patch = zeroPaddedX[r - margin:r + margin + 1, 
                                c - margin:c + margin + 1]
            patchesData.append(patch)
            patchesLabels.append(label)
    
    return np.array(patchesData), np.array(patchesLabels)
