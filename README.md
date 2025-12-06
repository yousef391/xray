# Chest X-Ray Pneumonia Classification using Deep Learning

## 🎯 Project Goal

This project aims to develop an automated system for detecting pneumonia from chest X-ray images using state-of-the-art deep learning models. The goal is to assist medical professionals in early diagnosis by providing accurate, fast, and interpretable predictions through computer vision techniques.

### Key Objectives:
- **Automated Diagnosis**: Classify chest X-ray images as either "NORMAL" or "PNEUMONIA"
- **High Accuracy**: Achieve robust performance using transfer learning with pre-trained models
- **Model Interpretability**: Provide visual explanations (Grad-CAM, Attention Maps) to understand model decisions
- **Comprehensive Evaluation**: Generate detailed metrics and visualizations for model assessment
- **Model Comparison**: Compare different architectures (ResNet50 vs Vision Transformer) to identify the best approach

## 📊 Dataset

The project uses the **Chest X-Ray Images (Pneumonia)** dataset, which contains chest X-ray images organized into three categories:

- **Train Set**: Training images for model learning
- **Validation Set**: Images for hyperparameter tuning and model selection
- **Test Set**: Independent test set for final evaluation

### Class Distribution:
- **NORMAL**: Healthy chest X-rays without pneumonia
- **PNEUMONIA**: Chest X-rays showing signs of pneumonia

The dataset is automatically loaded using PyTorch's `ImageFolder` utility, which organizes images by class folders.

## 🤖 Models Implemented

### 1. ResNet50
- **Architecture**: Deep residual network with 50 layers
- **Pre-trained**: ImageNet weights for transfer learning
- **Fine-tuning**: Custom classification head for binary classification
- **Interpretability**: Grad-CAM visualization for attention regions

### 2. Vision Transformer (ViT)
- **Architecture**: Vision Transformer (ViT-Base, patch size 16)
- **Pre-trained**: ImageNet weights
- **Fine-tuning**: Custom classification head
- **Interpretability**: Attention rollout visualization

## ✨ Features

### 1. **Data Preprocessing**
- Image resizing to 224x224 pixels
- Data augmentation (random flips, rotations, color jitter)
- ImageNet normalization for pre-trained models

### 2. **Training Pipeline**
- Custom training loop with validation monitoring
- Best model checkpointing based on validation AUC
- Progress tracking with tqdm
- Training history visualization

### 3. **Model Evaluation**
- Comprehensive metrics: Accuracy, AUC-ROC, Precision, Recall, F1-Score
- Confusion matrix visualization
- ROC curve analysis
- Precision-Recall curve
- Prediction probability distributions

### 4. **Model Interpretability**
- **Grad-CAM**: Gradient-weighted Class Activation Mapping for ResNet50
  - Highlights important regions in the image that influenced the prediction
  - Visual heatmaps overlaid on original images
- **Attention Rollout**: For Vision Transformer models
  - Shows which image patches the model focuses on

### 5. **Visualizations**
- Dataset exploration (sample images, class distribution)
- Training history plots (loss, accuracy, metrics over epochs)
- Evaluation visualizations (confusion matrix, ROC, PR curves)
- Model comparison charts
- Enhanced Grad-CAM visualizations

## 🚀 Getting Started

### Prerequisites

```bash
pip install torch torchvision
pip install timm  # For Vision Transformer models
pip install scikit-learn
pip install matplotlib seaborn
pip install opencv-python
pip install tqdm
pip install pillow
```

### Installation

1. Clone or download this repository
2. Ensure you have the chest X-ray dataset in the following structure:
   ```
   chest_xray/
   ├── train/
   │   ├── NORMAL/
   │   └── PNEUMONIA/
   ├── val/
   │   ├── NORMAL/
   │   └── PNEUMONIA/
   └── test/
       ├── NORMAL/
       └── PNEUMONIA/
   ```

3. Update the `DATA_DIR` path in the notebook to point to your dataset location

### Usage

1. Open `projectxai.ipynb` in Jupyter Notebook or Google Colab
2. Run all cells sequentially
3. The notebook will:
   - Load and visualize the dataset
   - Train ResNet50 model
   - Evaluate on test set
   - Generate Grad-CAM visualizations
   - Optionally train Vision Transformer
   - Create comprehensive evaluation visualizations

### Configuration

Key hyperparameters can be adjusted in the notebook:

```python
BATCH_SIZE = 16          # Batch size for training
IMG_SIZE = 224           # Input image size
NUM_EPOCHS = 8           # Number of training epochs
LEARNING_RATE = 1e-4     # Learning rate for ResNet50
NUM_WORKERS = 4          # Data loading workers
```

## 📁 Project Structure

```
xray/
├── projectxai.ipynb          # Main notebook with all code
├── README.md                  # This file
├── best_resnet50.pth         # Saved ResNet50 model (generated)
└── best_vit.pth              # Saved ViT model (generated, optional)
```

## 📈 Results & Metrics

The model evaluation includes:

- **Accuracy**: Overall classification accuracy
- **AUC-ROC**: Area under the ROC curve (measures model's ability to distinguish between classes)
- **Precision**: Proportion of positive predictions that are correct
- **Recall (Sensitivity)**: Proportion of actual positives correctly identified
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed breakdown of true/false positives and negatives

### Expected Performance

Based on the implementation:
- ResNet50 typically achieves **~90% accuracy** and **~96% AUC-ROC** on the test set
- Vision Transformer performance varies but generally competitive

*Note: Actual results depend on dataset quality, training duration, and hyperparameters.*

## 🔍 Model Interpretability

### Grad-CAM Visualization
Grad-CAM highlights the regions in chest X-ray images that the model considers most important for making predictions. This helps:
- **Validate model behavior**: Ensure the model focuses on relevant lung regions
- **Build trust**: Medical professionals can see what the model "sees"
- **Debug issues**: Identify if the model focuses on irrelevant features

### Attention Maps (ViT)
For Vision Transformer models, attention rollout visualizations show which image patches receive the most attention, providing insights into the model's decision-making process.

## 🛠️ Technical Details

### Training Strategy
- **Transfer Learning**: Leverages pre-trained ImageNet weights
- **Data Augmentation**: Reduces overfitting and improves generalization
- **Early Stopping**: Model checkpointing based on validation AUC
- **Adam Optimizer**: Adaptive learning rate optimization

### Evaluation Strategy
- **Independent Test Set**: Final evaluation on unseen data
- **Multiple Metrics**: Comprehensive assessment beyond accuracy
- **Statistical Analysis**: Detailed confusion matrix breakdown

## 📝 Notebook Structure

1. **Imports & Setup**: Library imports and configuration
2. **Data Loading**: Dataset preparation and visualization
3. **Model Definitions**: ResNet50 and ViT model architectures
4. **Training Functions**: Training loops and evaluation functions
5. **Interpretability Tools**: Grad-CAM and attention visualization
6. **Main Execution**: Training, evaluation, and visualization pipeline
7. **Comprehensive Visualizations**: Final evaluation and comparison plots

## 🎓 Use Cases

- **Medical Research**: Study deep learning applications in medical imaging
- **Educational**: Learn transfer learning and model interpretability
- **Prototype Development**: Base for building production medical diagnosis systems
- **Model Comparison**: Compare CNN vs Transformer architectures

## ⚠️ Important Notes

- **Not for Clinical Use**: This is a research/educational project. Do not use for actual medical diagnosis without proper validation and regulatory approval.
- **Dataset Quality**: Model performance heavily depends on dataset quality and balance
- **GPU Recommended**: Training is significantly faster on GPU (CUDA)
- **Medical Disclaimer**: Always consult qualified medical professionals for actual diagnosis

## 🔮 Future Enhancements

Potential improvements:
- Multi-class classification (different types of pneumonia)
- Ensemble methods combining multiple models
- Real-time inference API
- Integration with medical imaging systems
- Advanced data augmentation techniques
- Cross-validation for more robust evaluation
- Model quantization for deployment

## 📚 References

- [Chest X-Ray Dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- [ResNet Paper](https://arxiv.org/abs/1512.03385)
- [Vision Transformer Paper](https://arxiv.org/abs/2010.11929)
- [Grad-CAM Paper](https://arxiv.org/abs/1610.02391)

## 👤 Author

Developed as part of a deep learning project for medical image classification.

## 📄 License

This project is for educational and research purposes. Please ensure compliance with dataset licenses and medical data regulations.

---

**Remember**: This tool is designed for educational and research purposes. Always consult medical professionals for actual diagnosis and treatment decisions.

