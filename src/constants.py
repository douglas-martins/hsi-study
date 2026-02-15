import numpy as np

# Indian Pines class names (16 agricultural classes + background)
CLASS_NAMES = {
    0: 'Background (unlabeled)',
    1: 'Alfalfa',
    2: 'Corn-notill',           # Corn with no tillage
    3: 'Corn-mintill',          # Corn with minimum tillage
    4: 'Corn',                  # Regular corn
    5: 'Grass-pasture',
    6: 'Grass-trees',
    7: 'Grass-pasture-mowed',
    8: 'Hay-windrowed',
    9: 'Oats',
    10: 'Soybean-notill',       # Soybean with no tillage
    11: 'Soybean-mintill',      # Soybean with minimum tillage
    12: 'Soybean-clean',        # Clean-tilled soybean
    13: 'Wheat',
    14: 'Woods',
    15: 'Buildings-Grass-Trees-Drives',
    16: 'Stone-Steel-Towers'
}

# Define a professional colormap for Indian Pines land cover classes
# Based on cartographic principles and semantic meaning
LANDCOVER_COLORS = {
    0: '#000000',   # Background - Black (no data)
    1: '#FF6B6B',   # Alfalfa - Light red (distinct crop)
    2: '#C7F464',   # Corn-notill - Yellow-green (no-till crop)
    3: '#95E06C',   # Corn-mintill - Medium green (min-till crop)
    4: '#FFD93D',   # Corn - Bright yellow (regular corn)
    5: '#A8E6CF',   # Grass-pasture - Light mint green
    6: '#74B49B',   # Grass-trees - Medium green-blue
    7: '#D4F1C5',   # Grass-pasture-mowed - Very light green
    8: '#F4A261',   # Hay-windrowed - Orange-brown (dried hay)
    9: '#FFF59D',   # Oats - Light yellow (grain)
    10: '#8BC34A',  # Soybean-notill - Lime green
    11: '#66BB6A',  # Soybean-mintill - Medium green
    12: '#43A047',  # Soybean-clean - Darker green
    13: '#F9C74F',  # Wheat - Golden yellow (grain)
    14: '#2D5016',  # Woods - Dark forest green
    15: '#7D7D7D',  # Buildings-Grass-Trees-Drives - Gray (urban)
    16: '#424242',  # Stone-Steel-Towers - Dark gray (infrastructure)
}

def calculate_indices(data):
    """
    Calculate common spectral indices.
    
    Note: Band indices are approximate for AVIRIS sensor
    """
    # Approximate band indices for key wavelengths
    red_band = 29     # ~650nm
    nir_band = 43     # ~800nm
    blue_band = 9     # ~470nm
    green_band = 19   # ~550nm
    swir_band = 120   # ~1650nm
    
    red = data[:, :, red_band].astype(float)
    nir = data[:, :, nir_band].astype(float)
    blue = data[:, :, blue_band].astype(float)
    green = data[:, :, green_band].astype(float)
    swir = data[:, :, swir_band].astype(float)
    
    # Avoid division by zero
    eps = 1e-10
    
    # NDVI: Normalized Difference Vegetation Index
    # Range: -1 to 1 (higher = more vegetation)
    ndvi = (nir - red) / (nir + red + eps)
    
    # EVI: Enhanced Vegetation Index (less sensitive to atmosphere)
    evi = 2.5 * (nir - red) / (nir + 6*red - 7.5*blue + 1 + eps)
    
    # NDWI: Normalized Difference Water Index
    # Higher values = more water content
    ndwi = (green - nir) / (green + nir + eps)
    
    # NDBI: Normalized Difference Built-up Index
    # Higher values = built-up areas
    ndbi = (swir - nir) / (swir + nir + eps)
    
    return {
        'NDVI': ndvi,
        'EVI': evi,
        'NDWI': ndwi,
        'NDBI': ndbi
    }

def spectral_angle(s1, s2):
    """
    Calculate spectral angle between two spectra (in degrees).
    
    SAM treats spectra as vectors and measures the angle between them.
    Invariant to illumination intensity (scaling).
    """
    # Normalize vectors
    norm1 = np.linalg.norm(s1)
    norm2 = np.linalg.norm(s2)
    
    if norm1 == 0 or norm2 == 0:
        return 90  # Maximum angle if one is zero
    
    # Cosine of angle
    cos_angle = np.dot(s1, s2) / (norm1 * norm2)
    cos_angle = np.clip(cos_angle, -1, 1)  # Handle numerical errors
    
    # Angle in degrees
    angle = np.arccos(cos_angle) * 180 / np.pi
    return angle
