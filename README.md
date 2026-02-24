# Flower Classification using PyTorch (102 Categories)

## Description

This project implements a deep learning-based image classifier capable of recognizing **102 different flower species** using the [Oxford 102 Flower Dataset](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/index.html). It leverages **transfer learning** with a pretrained **ResNet-50** backbone in PyTorch, applying a two-phase training strategy — first training only the classifier head, then fine-tuning the full network. The model achieves strong validation accuracy through modern training techniques including OneCycleLR scheduling, Automatic Mixed Precision (AMP), label smoothing, and data augmentation.

---

## Features

- **Transfer Learning** with ResNet-50 (pretrained on ImageNet)
- **Two-Phase Training**: frozen backbone → full fine-tuning for optimal convergence
- **Data Augmentation**: random crop, rotation, horizontal flip, color jitter
- **OneCycleLR Scheduler** for learning rate warmup and cosine annealing
- **Automatic Mixed Precision (AMP)** for faster GPU training
- **Label Smoothing** and **Gradient Clipping** for better generalization
- **Comprehensive Evaluation**:
  - Top-1 and Top-5 accuracy
  - 102×102 confusion matrix heatmap
  - Top 10 most confused flower pairs analysis
  - Per-class accuracy breakdown
- **Model Checkpointing** — saves the best model during training
- **Individual Image Prediction** with visualization

---

## Tech Stack

| Component        | Technology                          |
|------------------|-------------------------------------|
| Language         | Python 3.x                          |
| Framework        | PyTorch, TorchVision                |
| Pretrained Model | ResNet-50 (ImageNet weights)        |
| Data Handling    | torchvision.datasets.ImageFolder    |
| Visualization    | Matplotlib, Seaborn                 |
| Metrics          | scikit-learn (confusion matrix, classification report) |
| Data Analysis    | Pandas, NumPy                       |
| Environment      | Google Colab (GPU recommended)      |

---

## Project Architecture

```
Input (Flower Images)
        │
        ▼
┌─────────────────────┐
│  Data Augmentation   │  (RandomCrop, Rotation, Flip, ColorJitter)
│  & Preprocessing     │  (Resize, CenterCrop, ImageNet Normalization)
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│   ResNet-50 Backbone │  (Pretrained, partially frozen)
│   (Feature Extractor)│
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  Custom Classifier   │  (Dropout → Linear → ReLU → BatchNorm → Linear)
│  Head (102 classes)  │
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  Training Pipeline   │  (AdamW + OneCycleLR + AMP + Label Smoothing)
│  Phase 1: Head only  │
│  Phase 2: Full model │
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  Evaluation Suite    │  (Top-k Accuracy, Confusion Matrix,
│                      │   Per-Class Accuracy, Confused Pairs)
└─────────────────────┘
```

---

## Dataset

- **Name**: Oxford 102 Category Flower Dataset
- **Source**: [VGG — University of Oxford](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/index.html)
- **Classes**: 102 flower species
- **Splits**: Train / Validation / Test
- **Format**: Images organized in class-wise subfolders (compatible with `ImageFolder`)

---

## Installation & Setup

### Prerequisites
- Python 3.8+
- GPU recommended (CUDA-compatible) — works on CPU but slower

### Install Dependencies

```bash
pip install torch torchvision numpy matplotlib seaborn scikit-learn pandas tqdm
```

### Dataset Setup

1. Download the 102 Flower Dataset from the [Oxford VGG page](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/index.html) or use the provided download commands in the notebook.
2. Organize images into the following folder structure:

```
flower_data/
├── train/
│   ├── 1/
│   ├── 2/
│   └── ... (102 class folders)
├── valid/
│   ├── 1/
│   ├── 2/
│   └── ... (102 class folders)
├── test/
│   └── 0/  (all test images in one folder)
└── cat_to_name.json
```

3. Place `cat_to_name.json` (category-to-flower-name mapping) in the dataset root.

---

## How to Run

### Option 1: Google Colab (Recommended)
1. Upload the notebook to [Google Colab](https://colab.research.google.com/)
2. Enable GPU: `Runtime → Change runtime type → GPU`
3. Upload the dataset to Google Drive under `MyDrive/flower_data/`
4. Run all cells sequentially

### Option 2: Local Machine
1. Clone this repository:
   ```bash
   git clone https://github.com/Vignan2659/flower-classification-pytorch.git
   cd flower-classification-pytorch
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Update the `data_dir` path in the notebook to point to your local dataset folder
4. Run the notebook using Jupyter:
   ```bash
   jupyter notebook flower_classification_PyTorch.ipynb
   ```

---

## Sample Output

### Training Progress
The model trains in two phases:
- **Phase 1** (15 epochs): Classifier head training with frozen backbone
- **Phase 2** (5 epochs): Full fine-tuning with lower learning rate

### Reported Results (from notebook)
- **Validation Accuracy**: ~96%
- **Test Accuracy**: ~95%

### Visualizations Generated
- Training & validation loss/accuracy curves
- Batch visualization of augmented flower images
- 102×102 confusion matrix heatmap
- Top 10 most confused flower pairs (bar chart)
- Per-class accuracy bar plot (all 102 categories)
- Individual image predictions with labels

---

## Repository Structure

```
flower-classification-pytorch/
├── flower_classification_PyTorch.ipynb   # Main project notebook (all code & analysis)
├── README.md                             # Project documentation
├── requirements.txt                      # Python dependencies
├── .gitignore                            # Git ignore rules
└── cat_to_name.json                      # Flower category → name mapping (if included)
```

| File / Folder | Description |
|---|---|
| `flower_classification_PyTorch.ipynb` | Complete end-to-end notebook: data loading, augmentation, model building, two-phase training, evaluation, and advanced analysis |
| `README.md` | Project overview, setup instructions, and documentation |
| `requirements.txt` | List of required Python packages |
| `.gitignore` | Excludes datasets, model weights, cache files, and environment folders |
| `cat_to_name.json` | JSON mapping of numeric class labels to human-readable flower names |

---

## Contributors

| Contributor | Role |
|---|---|
| **Contributor 1** | Project development and implementation |
| **Contributor 2** | Testing, evaluation, and documentation |

---

## License

This project is developed for academic purposes. The dataset is provided by the [Visual Geometry Group, University of Oxford](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/index.html).
