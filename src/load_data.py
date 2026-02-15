import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

data_path = Path(__file__).parent.parent / 'data'
data = sio.loadmat(data_path / 'Indian_pines_corrected.mat')['indian_pines_corrected']
labels = sio.loadmat(data_path / 'Indian_pines_gt.mat')['indian_pines_gt']
