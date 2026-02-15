# Hyperspectral Image Classification: A Comparative Study of Machine Learning and Deep Learning Approaches 🛰️

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Dataset](https://img.shields.io/badge/dataset-Kaggle-20BEFF.svg)
![Status](https://img.shields.io/badge/status-Active-success.svg)
![Notebooks](https://img.shields.io/badge/notebooks-13-yellow.svg)
![uv](https://img.shields.io/badge/installer-uv-purple?logo=uv)

*A comprehensive educational framework for land cover classification using CNN-1D, SVM, and CNN-3D models*

- **Author**: Douglas Martins ([@douglas-martins](https://github.com/douglas-martins))
- **Institution**: Universidade do Vale do Itajaí (UNIVALI)
- **Dataset**: [HSI Study Datasets on Kaggle](https://www.kaggle.com/datasets/douglasfabiamartins/hsi-study-datasets)

---

## 📊 Abstract

This repository presents a systematic comparison of machine learning and deep learning approaches for hyperspectral image (HSI) classification in agricultural land cover mapping. We implement and evaluate three distinct methodologies:

- **CNN-1D** (1D Convolutional Neural Network): Pixel-based spectral feature learning achieving **82.11% Overall Accuracy**
- **SVM-RBF** (Support Vector Machine with RBF kernel): Classical machine learning approach with **75.90% OA**
- **CNN-3D** (3D Convolutional Neural Network): Spatial-spectral patch-based classification achieving **98% OA** (pre-trained)

Through 13 sequential Jupyter notebooks, we demonstrate the complete machine learning pipeline from raw hyperspectral data exploration to cross-dataset validation, providing an educational framework for researchers and practitioners in remote sensing.

### 🎯 Key Contributions

- **Reproducible Methodology**: Complete end-to-end workflow from data preprocessing to model deployment
- **Educational Design**: 13 progressively complex notebooks with detailed explanations and visualizations
- **Multi-Dataset Validation**: Cross-validation across Indian Pines, Pavia University, and Salinas datasets
- **Generalization Analysis**: CNN-1D achieves 94.8% on Pavia and 96.1% on Salinas after training on Indian Pines
- **Open Science**: All code, pre-trained models, and datasets publicly available

---

## 🔬 Problem Statement

### The Challenge of Hyperspectral Classification

Hyperspectral imaging (HSI) captures hundreds of narrow spectral bands across the electromagnetic spectrum, producing rich spectral signatures for each pixel. However, this high dimensionality introduces several challenges:

1. **Curse of Dimensionality**: 200 spectral bands with limited labeled samples (e.g., only 20 pixels for "Oats" class)
2. **Class Imbalance**: Majority class (Soybean-mintill: 2,455 pixels) vs minority class (Oats: 20 pixels) = **122:1 ratio**
3. **Spectral Similarity**: Agricultural crops with similar biochemical properties have nearly identical spectral signatures
4. **Spatial Context**: Pixel-based approaches ignore valuable spatial autocorrelation in agricultural scenes

### Real-World Applications 🌾

- **Precision agriculture**: Crop health monitoring and yield prediction
- **Environmental monitoring**: Land use/land cover change detection
- **Disaster response**: Rapid damage assessment from airborne/satellite HSI
- **Urban planning**: Impervious surface mapping and vegetation monitoring

---

<details>
<summary><b>📁 Datasets (click to expand)</b></summary>

### Benchmark Hyperspectral Datasets

All datasets are publicly available on Kaggle: [douglasfabiamartins/hsi-study-datasets](https://www.kaggle.com/datasets/douglasfabiamartins/hsi-study-datasets)

| Dataset | Spatial Resolution | Spectral Bands | Classes | Scene Type | Year | Sensor |
|---------|-------------------|----------------|---------|------------|------|--------|
| **Indian Pines** | 145×145 px | 200 bands | 16 | Agricultural (Indiana, USA) | 1992 | AVIRIS |
| **Pavia University** | 610×340 px | 103 bands | 9 | Urban (Pavia, Italy) | 2003 | ROSIS |
| **Salinas** | 512×217 px | 204 bands | 16 | Agricultural (California, USA) | 1998 | AVIRIS |

### Indian Pines Details

**Ground Truth Classes** (16 agricultural land covers):

1. Alfalfa (46 samples)
2. Corn-notill (1,428 samples)
3. Corn-mintill (830 samples)
4. Corn (237 samples)
5. Grass-pasture (483 samples)
6. Grass-trees (730 samples)
7. Grass-pasture-mowed (28 samples)
8. Hay-windrowed (478 samples)
9. Oats (20 samples)
10. Soybean-notill (972 samples)
11. Soybean-mintill (2,455 samples)
12. Soybean-clean (593 samples)
13. Wheat (205 samples)
14. Woods (1,265 samples)
15. Buildings-Grass-Trees-Drives (386 samples)
16. Stone-Steel-Towers (93 samples)

**Total labeled pixels**: 10,249 (48.75% of image)
**Background pixels**: 10,776 (51.25%)

### Dataset Download

```bash
# Install Kaggle CLI
pip install kaggle

# Configure API credentials (see Kaggle documentation)
# Download datasets (automatic extraction)
kaggle datasets download -d douglasfabiamartins/hsi-study-datasets --unzip -p data/
```

For detailed setup instructions, see [data/README.md](data/README.md).

</details>

---

## 🧬 Methodology

### Preprocessing Pipeline

```mermaid
flowchart LR
    A[Load .mat files] --> B[Reshape to 2D\nH×W×Bands → Pixels×Bands]
    B --> C[Remove Background\nClass 0]
    C --> D[PCA Reduction\n200→30 components]
    D --> E[Train/Test Split\n70/30 stratified]
    E --> F1[CNN-1D Training]
    E --> F2[SVM Training]
    E --> F3[CNN-3D Patch Extraction]
```

### Model Architectures

#### CNN-1D: Pixel-Based Spectral Learning

**Input**: Single pixel spectrum (30 PCA components)

```
Input(30,1,1) → Conv1D(16,k=9) → Conv1D(32,k=3) → Conv1D(64,k=3) → Conv1D(64,k=3)
  → Flatten → Dense(128) → Dropout(0.3) → Dense(64) → Dropout(0.3) → Softmax(16)
```

**Key Hyperparameters**:
- Optimizer: Adam (lr=0.001)
- Loss: Categorical cross-entropy
- Epochs: 200 with early stopping
- Batch size: 32
- Total parameters: ~157,000

#### SVM: Classical Kernel Method

**Pipeline**: PCA(30) → StandardScaler → SVC(kernel='rbf', C=1000, class_weight='balanced')

**Advantages**: Strong theoretical guarantees, works well with limited samples, fast inference

#### CNN-3D: Spatial-Spectral Patch Learning

**Input**: 19×19 spatial patch × 30 PCA bands

Exploits spatial autocorrelation: in agricultural scenes, neighboring pixels within a field share the same class with >90% probability.

---

## 📈 Results & Discussion

### Quantitative Performance (Indian Pines Dataset)

| Model | Overall Accuracy | Average Accuracy | Cohen's Kappa | Inference Speed |
|-------|-----------------|------------------|---------------|-----------------|
| **CNN-1D** | **82.11%** | **78.13%** | **0.796** | Fast (pixel-based) |
| **SVM-RBF** | 75.90% | 70.36% | 0.676 | Very Fast |
| **CNN-3D (pre-trained)** | 98.00% | 95.00% | 0.975 | Slow (patch-based) |

### Cross-Dataset Generalization (CNN-1D)

| Training Dataset | Test Dataset | Overall Accuracy | Interpretation |
|-----------------|--------------|------------------|----------------|
| Indian Pines | **Pavia University** | **94.8%** | Excellent generalization to urban scene |
| Indian Pines | **Salinas** | **96.1%** | Excellent generalization to different agricultural region |

**Key Finding**: The CNN-1D model trained on Indian Pines generalizes remarkably well to completely different scenes (different sensors, geographic locations, land cover types), demonstrating that learned spectral features transfer across HSI datasets.

<details>
<summary><b>📊 Confusion Matrices and Per-Class Analysis</b></summary>

### Most Challenging Classes (lowest accuracies)

1. **Oats** (20 samples): Insufficient training data
2. **Grass-pasture-mowed** (28 samples): Rare class, spectrally similar to unmowed grass
3. **Corn vs Soybean variants**: Spectral overlap between no-till crops

### Best Performing Classes

1. **Hay-windrowed**: 100% recall (distinct spectral signature)
2. **Woods**: 98% accuracy (large sample size, distinct NIR response)
3. **Wheat**: 96% accuracy (unique grain spectral pattern)

See [steps/10_Evaluation_Metrics_Deep_Dive.ipynb](steps/10_Evaluation_Metrics_Deep_Dive.ipynb) for detailed per-class metrics and statistical significance testing.

</details>

### Discussion: Why Spatial Context Matters

The **15.89% accuracy gain** from CNN-1D (82.11%) to CNN-3D (98%) demonstrates the **critical importance of spatial context** in HSI classification:

- **Spatial Autocorrelation**: 91.4% of pixels in a 19×19 window share the center pixel's class
- **Disambiguation**: When spectral signatures overlap (Corn-notill vs Soybean-notill), spatial neighbors provide disambiguating evidence
- **Physical Validity**: Agricultural fields are contiguous spatial regions, not random pixel distributions

**Trade-off**: CNN-3D requires 361× more memory per prediction (19×19 patch vs 1 pixel) and ~10× slower inference.

---

## 📂 Repository Structure

```
hsi-study/
├── README.md                          # This file
├── pyproject.toml                     # Python dependencies (uv package manager)
├── data/                              # Datasets and pre-trained models
│   ├── README.md                      # Dataset download instructions
│   ├── Indian_pines_corrected.mat     # (Download from Kaggle)
│   ├── Indian_pines_gt.mat            # (Download from Kaggle)
│   ├── PaviaU.mat                     # (Download from Kaggle)
│   ├── Salinas_corrected.mat          # (Download from Kaggle)
│   ├── pca_*.pkl                      # Pre-fitted PCA transformers
│   └── Test_T4_CNN3D_*_split_new/     # Pre-trained CNN-3D models
├── src/                               # Reusable Python modules
│   ├── constants.py                   # Class names, color maps, spectral indices
│   ├── load_data.py                   # Data loading utilities
│   ├── cnn_3d_helpers.py              # Patch extraction for CNN-3D
│   └── figures_utils.py               # Visualization utilities
├── steps/                             # 13 sequential Jupyter notebooks
│   ├── 01_Data_Exploration.ipynb
│   ├── 02_Visualizing_HSI_Cube.ipynb
│   ├── 03_Class_Distribution_Analysis.ipynb
│   ├── 04_Spectral_Signature_Analysis.ipynb
│   ├── 05_Dimensionality_Reduction.ipynb
│   ├── 06_Understanding_the_CNN_1D.ipynb
│   ├── 07_Understanding_the_SVM_Pipeline.ipynb
│   ├── 08_Comparing_Model_Results.ipynb
│   ├── 09_Generating_Classification_Maps.ipynb
│   ├── 10_Evaluation_Metrics_Deep_Dive.ipynb
│   ├── 11_Hyperparameter_Experimentation.ipynb
│   ├── 12_Train_Test_Split_Experiments.ipynb
│   └── 13_Evaluate_on_Different_Datasets.ipynb
└── output/                            # Generated classification maps
    └── classification_maps/
```

### Notebook Workflow (13 Steps)

**Phase 1: Data Understanding (Steps 1-5)**
- Explore HSI cube structure and spectral bands
- Analyze class distribution and imbalance
- Visualize spectral signatures per land cover class
- Apply PCA dimensionality reduction

**Phase 2: Model Training & Comparison (Steps 6-8)**
- Train CNN-1D from scratch
- Train SVM with optimized hyperparameters
- Compare performance with pre-trained CNN-3D

**Phase 3: Evaluation & Visualization (Steps 9-10)**
- Generate publication-quality classification maps
- Deep dive into evaluation metrics (OA, AA, Kappa, confusion matrices)

**Phase 4: Advanced Topics (Steps 11-13)**
- Hyperparameter sensitivity analysis
- Train/test split experiments
- Cross-dataset generalization validation

---

<details>
<summary><b>⚙️ Installation & Setup (click to expand)</b></summary>

### Prerequisites

- Python 3.10 or higher
- 8GB RAM minimum (16GB recommended for CNN-3D)
- GPU optional but recommended for training

### Step 1: Clone Repository

```bash
git clone https://github.com/douglasfabiamartins/hsi-study.git
cd hsi-study
```

### Step 2: Install Dependencies

This project uses [uv](https://github.com/astral-sh/uv) for fast dependency management:

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -e .
```

**Alternative (pip)**:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install gdal numpy scipy scikit-learn tensorflow matplotlib seaborn ipykernel
```

**Key Dependencies**:
- `tensorflow` - Deep learning framework
- `scikit-learn>=1.7.2` - Machine learning library
- `gdal>=3.12.2` - Geospatial data processing
- `numpy>=2.2.6` - Numerical computing
- `scipy>=1.15.3` - Scientific computing
- `matplotlib>=3.10.8`, `seaborn>=0.13.2` - Visualization

### Step 3: Download Datasets

```bash
# Install Kaggle CLI
pip install kaggle

# Download datasets (requires Kaggle API credentials)
kaggle datasets download -d douglasfabiamartins/hsi-study-datasets --unzip -p data/
```

**For detailed Kaggle setup** (API token configuration, troubleshooting), see [data/README.md](data/README.md).

### Step 4: Launch Notebooks

```bash
jupyter notebook steps/01_Data_Exploration.ipynb
```

**Recommended Order**: Follow notebooks 01 → 13 sequentially for the complete learning experience.

</details>

---

<details>
<summary><b>🏗️ Detailed Model Architectures (click to expand)</b></summary>

### CNN-1D Architecture

```python
from tensorflow import keras

model = keras.Sequential([
    # Input: (30, 1) - 30 PCA components reshaped for Conv1D
    keras.layers.Conv1D(16, kernel_size=9, activation='relu', input_shape=(30, 1)),
    keras.layers.Conv1D(32, kernel_size=3, activation='relu'),
    keras.layers.Conv1D(64, kernel_size=3, activation='relu'),
    keras.layers.Conv1D(64, kernel_size=3, activation='relu'),
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(16, activation='softmax')  # 16 classes
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```

**Total Parameters**: ~157,000
**Training Time**: ~5 minutes on GPU (Indian Pines)

### SVM Pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC

pipeline = Pipeline([
    ('pca', PCA(n_components=30, whiten=True)),
    ('scaler', StandardScaler()),
    ('svm', SVC(kernel='rbf', C=1000, gamma='scale', class_weight='balanced'))
])
```

**Training Time**: ~2 minutes on CPU (Indian Pines)

### CNN-3D Architecture (Pre-trained)

**Input**: (19, 19, 30, 1) - 19×19 spatial patch, 30 PCA bands, 1 channel

The pre-trained model uses 3D convolutions to learn both spatial and spectral features simultaneously. See [steps/08_Comparing_Model_Results.ipynb](steps/08_Comparing_Model_Results.ipynb) for inference examples.

**Training Time**: ~45 minutes on GPU (Indian Pines)

</details>

---

## 📊 Evaluation Metrics Explained

### Overall Accuracy (OA)

$$\text{OA} = \frac{\text{Number of correctly classified pixels}}{\text{Total number of test pixels}}$$

**Limitation**: Dominated by majority classes. A model predicting only "Soybean-mintill" (23.8% of data) would achieve ~24% OA while failing on all other classes.

### Average Accuracy (AA)

$$\text{AA} = \frac{1}{C} \sum_{i=1}^{C} \frac{\text{TP}_i}{\text{TP}_i + \text{FN}_i}$$

Where $C$ = number of classes. **Each class weighted equally** regardless of sample size.

**Importance**: Prevents ignoring rare but scientifically important classes (e.g., Oats, Alfalfa).

### Cohen's Kappa (κ)

$$\kappa = \frac{\text{OA} - P_e}{1 - P_e}$$

Where $P_e$ = expected accuracy due to chance alone.

**Interpretation**:
- κ > 0.80: Almost perfect agreement
- κ = 0.60–0.80: Substantial agreement
- κ = 0.40–0.60: Moderate agreement
- κ < 0.40: Poor agreement

**Why it matters**: Adjusts for class imbalance and random chance, providing a more robust performance measure than OA alone.

---

<details>
<summary><b>📚 Citation (click to expand)</b></summary>

If you use this work in your research, please cite:

```bibtex
@mastersthesis{martins2026hsi,
  author  = {Martins, Douglas},
  title   = {Hyperspectral Image Classification: A Comparative Study of Machine Learning and Deep Learning Approaches},
  school  = {[Universidade do Vale do Itajaí]},
  year    = {2026},
  type    = {Master's Thesis},
  url     = {https://github.com/douglas-martins/hsi-study}
}
```

### Related Publications

This work builds upon foundational research in hyperspectral classification:

- **Indian Pines Dataset**: Baumgardner et al. (1992), "220 Band AVIRIS Hyperspectral Image Data Set: June 12, 1992 Indian Pines Test Site 3"
- **CNN for HSI**: Chen et al. (2016), "Deep Learning-Based Classification of Hyperspectral Data", *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*
- **Spatial-Spectral CNN**: Li et al. (2017), "Spectral-Spatial Classification of Hyperspectral Imagery with 3D Convolutional Neural Network", *Remote Sensing*

</details>

---

## 📄 License

This project is licensed under the **MIT License** - see [LICENSE](LICENSE) file for details.

### Dataset Licenses

- **Indian Pines**: Public domain (Purdue University)
- **Pavia University**: Public domain (University of Pavia)
- **Salinas**: Public domain (NASA AVIRIS)

All datasets available on Kaggle under open licenses.

---

## 🙏 Acknowledgments

- **Datasets**: Purdue University, University of Pavia, NASA AVIRIS program
- **Pre-trained CNN-3D Models**: Sydney Matheus de Souza for providing complete preprocessing pipeline and trained models
- **Kaggle**: For hosting the [HSI Study Datasets](https://www.kaggle.com/datasets/douglasfabiamartins/hsi-study-datasets)
- **Open Source Community**: TensorFlow, scikit-learn, GDAL contributors

Special thanks to the hyperspectral remote sensing community for maintaining these benchmark datasets for over 30 years.

---

## 🐛 Troubleshooting

**Common Issues**:

**"No module named 'osgeo'"**
- GDAL installation failed. On Ubuntu: `sudo apt-get install gdal-bin libgdal-dev`. On macOS: `brew install gdal`
- See [GDAL installation guide](https://gdal.org/download.html) for platform-specific instructions

**"Kaggle 401 Unauthorized"**
- API credentials not configured. Download `kaggle.json` from [Kaggle Account Settings](https://www.kaggle.com/settings/account)
- Place in `~/.kaggle/kaggle.json` and run `chmod 600 ~/.kaggle/kaggle.json`

**Out of Memory during CNN-3D**
- Reduce batch size in notebook: `batch_size=128` → `batch_size=32`
- Or use CPU-only mode (slower but uses less memory)

**For additional help**, see [data/README.md](data/README.md) troubleshooting section.

---

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -m 'Add improvement'`)
4. Push to branch (`git push origin feature/improvement`)
5. Open a Pull Request

