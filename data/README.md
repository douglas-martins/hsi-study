# 💿 Data Folder

This folder contains datasets and pre-trained models for the HSI classification project.

## 📥 Required Files

### Dataset Files (Download from Kaggle)

**Kaggle Dataset**: https://www.kaggle.com/datasets/douglasfabiamartins/hsi-study-datasets

### Instructions

#### 1. Install Kaggle CLI

First, install the Kaggle CLI tool:

```bash
pip install kaggle
```

📖 **Documentation**: [Kaggle API Installation Guide](https://github.com/Kaggle/kaggle-api#installation)

#### 2. Setup Kaggle API Credentials

**a) Get your API token:**
1. Go to [Kaggle Account Settings](https://www.kaggle.com/settings/account)
2. Scroll to the "API" section
3. Click "Create New Token" to download `kaggle.json`

**b) Configure the token:**

On **Linux/macOS**:
```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

On **Windows**:
```cmd
mkdir %USERPROFILE%\.kaggle
move %USERPROFILE%\Downloads\kaggle.json %USERPROFILE%\.kaggle\kaggle.json
```

📖 **Documentation**: [Kaggle API Authentication](https://github.com/Kaggle/kaggle-api#api-credentials)

#### 3. Download the Dataset

Navigate to your project directory and run:

```bash
cd /path/to/hsi-study
kaggle datasets download -d douglasfabiamartins/hsi-study-datasets --unzip -p data/
```

**Command breakdown:**
- `-d douglasfabiamartins/hsi-study-datasets` - Dataset identifier
- `--unzip` - Automatically extract files after download
- `-p data/` - Download to the `data/` folder

📖 **Documentation**: [Kaggle CLI Download Command](https://github.com/Kaggle/kaggle-api#datasets)

**Expected files after download** (~64 MB):
- `Indian_pines_corrected.mat` (5.7 MB) - HSI cube
- `Indian_pines_gt.mat` (1.1 KB) - Ground truth labels
- `PaviaU.mat` (33 MB) - HSI cube
- `PaviaU_gt.mat` (11 KB) - Ground truth labels
- `Salinas_corrected.mat` (25 MB) - HSI cube
- `Salinas_gt.mat` (4.2 KB) - Ground truth labels

### Pre-trained Models (Local Only)

These files are in this folder but **NOT in git** (too large ~59 MB):

- `Test_T4_CNN3D_IP_split_new/` (27 MB) - CNN-3D model for Indian Pines
- `Test_T4_CNN3D_PU_split_new/` (8.2 MB) - CNN-3D model for Pavia University
- `Test_T4_CNN3D_SA_split_new/` (24 MB) - CNN-3D model for Salinas

**Note**: These models are used in **Notebook 08** for model comparison. If you don't have them, you can:
1. Train your own CNN-3D models, OR
2. Skip notebook 08's CNN-3D comparison section

### Metadata Files (In Git)

These small files **ARE in git** (~120 KB):

- `pca_Test_T4_CNN3D_IP_split_new.pkl` (50 KB) - PCA transformer for Indian Pines
- `pca_Test_T4_CNN3D_PU_split_new.pkl` (27 KB) - PCA transformer for Pavia
- `pca_Test_T4_CNN3D_SA_split_new.pkl` (27 KB) - PCA transformer for Salinas
- `classification_report_CNN3D_IP_split_new.txt` (2.3 KB) - Model metrics
- `classification_report_CNN3D_PU_split_new.txt` (2.6 KB) - Model metrics
- `classification_report_CNN3D_SA_split_new.txt` (2.6 KB) - Model metrics

## 🔍 Verify Downloads

After downloading, verify file integrity:

```python
import hashlib

def verify_file(filepath, expected_md5):
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    actual = hash_md5.hexdigest()
    return actual == expected_md5

# Expected checksums
checksums = {
    'Indian_pines_corrected.mat': '66dbc9f4a9b7c9b1445f60a87b505101',
    'Indian_pines_gt.mat': '9414943dac1d80faaa9165c8b460510c',
    'PaviaU.mat': '165a3c7488995f54a19add47c7eed4cd',
    'PaviaU_gt.mat': 'b8c3ba44b077c26e24220463aa855bd3',
    'Salinas_corrected.mat': '485d8802f4a6b4ebc0767d48dd0da06b',
    'Salinas_gt.mat': '7b8da653a61bb0271b27b37fb926390f',
}

# Verify
for filename, expected in checksums.items():
    if verify_file(f'data/{filename}', expected):
        print(f'✅ {filename}')
    else:
        print(f'❌ {filename} - CHECKSUM MISMATCH!')
```

## 📂 Expected Folder Structure

After setup, your `data/` folder should look like:

```
data/
├── README.md (this file)
├── Indian_pines_corrected.mat          ← Download from Kaggle
├── Indian_pines_gt.mat                 ← Download from Kaggle
├── PaviaU.mat                          ← Download from Kaggle
├── PaviaU_gt.mat                       ← Download from Kaggle
├── Salinas_corrected.mat               ← Download from Kaggle
├── Salinas_gt.mat                      ← Download from Kaggle
├── Test_T4_CNN3D_IP_split_new/         ← Pre-trained model (local only)
├── Test_T4_CNN3D_PU_split_new/         ← Pre-trained model (local only)
├── Test_T4_CNN3D_SA_split_new/         ← Pre-trained model (local only)
├── pca_Test_T4_CNN3D_IP_split_new.pkl  ← In git
├── pca_Test_T4_CNN3D_PU_split_new.pkl  ← In git
├── pca_Test_T4_CNN3D_SA_split_new.pkl  ← In git
├── classification_report_CNN3D_IP_split_new.txt  ← In git
├── classification_report_CNN3D_PU_split_new.txt  ← In git
└── classification_report_CNN3D_SA_split_new.txt  ← In git
```

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/douglas-martins/hsi-study.git
cd hsi-study

# 2. Install dependencies
uv pip install -r requirements.txt  # or use pip/poetry

# 3. Download datasets from Kaggle (see instructions above)
kaggle datasets download -d douglasfabiamartins/hsi-study-datasets --unzip -p data/

# 4. Run notebooks
jupyter notebook steps/01_Data_Exploration.ipynb
```

## ⚠️ Troubleshooting

### Common Download Errors

**❌ "No such file or directory: Indian_pines_corrected.mat"**
- **Cause**: Dataset files not downloaded yet
- **Solution**: Follow the download instructions above
- **Verify**: Check that files exist in `data/` folder with `ls data/*.mat`

**❌ "kaggle: command not found"**
- **Cause**: Kaggle CLI not installed
- **Solution**: Install with `pip install kaggle`
- **Documentation**: [Kaggle API Installation](https://github.com/Kaggle/kaggle-api#installation)

**❌ "401 - Unauthorized"**
- **Cause**: Kaggle API credentials not configured or invalid
- **Solution**:
  1. Download API token from [Kaggle Settings](https://www.kaggle.com/settings/account)
  2. Place `kaggle.json` in `~/.kaggle/` directory
  3. Set permissions: `chmod 600 ~/.kaggle/kaggle.json`
- **Documentation**: [Kaggle API Authentication](https://github.com/Kaggle/kaggle-api#api-credentials)

**❌ "403 - Forbidden" or "Dataset not found"**
- **Cause**: Dataset is private or URL is incorrect
- **Solution**:
  1. Verify the dataset URL: [hsi-study-datasets](https://www.kaggle.com/datasets/douglasfabiamartins/hsi-study-datasets)
  2. Make sure you're logged into Kaggle with your account
  3. Check that the dataset is publicly accessible
- **Documentation**: [Kaggle Dataset Access](https://www.kaggle.com/docs/datasets)

**❌ "OSError: [Errno 13] Permission denied: '~/.kaggle/kaggle.json'"**
- **Cause**: Incorrect file permissions on API token
- **Solution**:
  - On Linux/macOS: `chmod 600 ~/.kaggle/kaggle.json`
  - On Windows: Right-click file → Properties → Security → Edit permissions
- **Documentation**: [Kaggle API Troubleshooting](https://github.com/Kaggle/kaggle-api#api-credentials)

**❌ "FileNotFoundError: Test_T4_CNN3D_IP_split_new"**
- **Cause**: Pre-trained CNN-3D models not included in Kaggle download
- **Solution**: These models are optional for most notebooks
  - Only needed for Notebook 08 (model comparison)
  - Download the full dataset including models, or skip that section
- **Note**: Models are now available in the Kaggle dataset (~123 MB total)

### Additional Help

- 📚 [Kaggle API Official Documentation](https://github.com/Kaggle/kaggle-api)
- 💬 [Kaggle Community Forums](https://www.kaggle.com/discussions)
- 🐛 [Report Issues](https://github.com/Kaggle/kaggle-api/issues)

## 📊 Dataset Information

| Dataset | Spatial | Spectral | Classes | Scene | Year |
|---------|---------|----------|---------|-------|------|
| **Indian Pines** | 145×145 | 200 bands | 16 | Agricultural, Indiana | 1992 |
| **Pavia University** | 610×340 | 103 bands | 9 | Urban, Italy | 2003 |
| **Salinas** | 512×217 | 204 bands | 16 | Agricultural, California | 1998 |

## 📄 License

Datasets are in the public domain. See Kaggle dataset page for details.
