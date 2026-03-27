# Intel Image Classification using Transfer Learning (MobileNetV2)

This project explores transfer learning using a pretrained MobileNetV2 model to classify natural scene images from the Intel Image Dataset (6 classes).

The goal is to understand how different fine-tuning strategies affect model performance, and to identify stable and effective approaches for adapting pretrained CNNs to new datasets.

---

## 🔍 Overview

Starting from a pretrained MobileNetV2 backbone (ImageNet weights), this project evaluates multiple strategies:

- Using the backbone as a frozen feature extractor  
- Fully fine-tuning the entire network  
- Partially unfreezing layers  
- Block-level fine-tuning of convolutional stages  

Each approach is compared based on validation accuracy, training stability, and generalization performance.

---

## ⚙️ Experiments

### Experiment 1: Frozen Backbone (Feature Extraction)
- Backbone fully frozen  
- Only classification head is trained  
- Focus on head architecture and regularization  

### Experiment 2: Full Fine-Tuning
- Entire network unfrozen  
- Evaluates sensitivity to learning rate and stability  

### Experiment 3: Partial Layer Unfreezing
- Only top N layers unfrozen  
- Balances feature preservation and adaptation  

### Experiment 4: Block-Level Fine-Tuning
- Unfreeze last K convolutional blocks  
- More structured control over backbone adaptation  

---

## 📊 Key Results

- Best performance achieved with **partial fine-tuning**
- Optimal configuration:
  - Unfreeze last **2 blocks**
  - Keep **BatchNorm frozen**
  - Learning rate: **2e-5**
- Validation Accuracy: **~0.919**

---

## 🧠 Key Insights

- Moderate fine-tuning outperforms both fully frozen and fully unfrozen models  
- Learning rate is the most critical factor in stable fine-tuning  
- Increasing model complexity does not guarantee better performance  
- Controlling BatchNorm behavior significantly impacts training stability  

---

## 🛠️ Tech Stack

- Python  
- TensorFlow / Keras  
- NumPy  
- Matplotlib  

---

## 📁 Project Structure
