# 🧠 Brain Tumor Analysis System

This project provides a **Streamlit-based web application** for analyzing brain MRI images.  
It integrates **deep learning models** for both **tumor classification** (detecting whether a tumor is present) and **tumor segmentation** (identifying tumor regions within the MRI scan).  

---

## 🚀 Features

- 📂 **Upload MRI Images**: Supports multiple formats (`.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`).
- 🔍 **Tumor Classification**:
  - Predicts whether a brain MRI scan indicates the presence of a tumor.
  - Displays probabilities for both *tumor* and *no tumor* classes.
  - Visual confidence bars for easy interpretation.
- 🎯 **Tumor Segmentation**:
  - Highlights tumor regions with overlay visualization.
  - Provides pixel-based tumor coverage statistics.
  - Option to download the segmentation mask.
- 🖼️ **Interactive Visualizations**:
  - Original MRI
  - Segmentation mask
  - Overlay of segmentation on the MRI

---

## ⚙️ Technologies Used

- **Python**
- **Streamlit** – Web app framework
- **TensorFlow / Keras** – Deep learning model handling
- **OpenCV** – Image preprocessing
- **Pillow (PIL)** – Image manipulation
- **Matplotlib & Seaborn** – Visualization

---

## 📊 Models Used

### 🔹 Classification
The notebook explored multiple CNN architectures for binary classification (*Tumor* vs. *No Tumor*).  
Key experiments included:
- **Custom CNN**  
  - Built with Conv2D, MaxPooling, Dropout, Dense layers.  
  - Trained with `binary_crossentropy`.  
- **ResNet50V2 (Transfer Learning)**  
  - Pretrained on ImageNet, fine-tuned last layers.  
  - Added Dense + Dropout on top for classification.  
- **VGG16 (Transfer Learning)**  
  - Used as feature extractor.  
  - Fine-tuned for improved accuracy.  

Findings:
- Data augmentation was crucial due to class imbalance.  
- Transfer learning models (ResNet, VGG16) outperformed the simple CNN.  
- **VGG16 showed the best generalization** and was chosen for integration into the Streamlit app.

### 🔹 Segmentation
- Implemented a **U-Net style segmentation network**.  
- Outputs binary masks highlighting tumor regions.  
- Post-processing with thresholding to select the best mask.  

📓 **Full Training & Evaluation Notebook**: [View on Kaggle](https://www.kaggle.com/code/rahmamabdelfattah/classification-segmentation-brain-tumor)

---

## 🖥️ How It Works

1. **Upload an MRI Image**.  
2. **Perform Analysis...**:
   - Tumor Classification  
   - Tumor Segmentation  
3. **View Results**:
   - Prediction probabilities with confidence bars.  
   - Segmentation visualization and tumor coverage percentage.  
4. **Download Segmentation Mask**.  

---

## 🙌 Acknowledgments

- **Datasets**:  
  - [Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection)  
  - [LGG MRI Segmentation Dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation/data)  

- **Deep learning architectures**: VGG, ResNet, U-Net.  
- **Tools**: Streamlit, TensorFlow, OpenCV, Pillow, Matplotlib, Seaborn.  

---
