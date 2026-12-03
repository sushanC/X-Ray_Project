# PneumoVision – Pneumonia Detection Using Deep Learning

## Overview

PneumoVision is a deep learning-based medical image classification project that detects pneumonia from chest X-ray images. The system uses Convolutional Neural Networks (CNNs) and Transfer Learning architectures to classify chest X-ray images into two categories: **NORMAL** and **PNEUMONIA**.

The project implements and compares multiple deep learning architectures to identify the model with the best classification performance.

## Features

- Automated pneumonia classification from chest X-ray images.
- Binary classification: NORMAL and PNEUMONIA.
- Implementation of four deep learning architectures.
- Transfer Learning using ImageNet-pretrained models.
- Image augmentation to improve model generalization.
- Class weighting to handle class imbalance.
- Model performance evaluation and comparison.
- Confusion matrix and ROC curve visualization.
- Individual chest X-ray image prediction.
- Best-performing model selection and saving.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Data Processing | NumPy, Pandas |
| Image Processing | Pillow |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Dataset | Kaggle Chest X-Ray Pneumonia Dataset |
| Development Environment | Google Colab |

## Deep Learning Models

Four architectures are implemented and evaluated:

1. **Custom CNN:** A custom convolutional neural network with convolution, batch normalization, max pooling, and dense layers.
2. **MobileNetV2:** A lightweight pretrained architecture used for transfer learning.
3. **DenseNet121:** A densely connected convolutional neural network used for feature extraction and fine-tuning.
4. **VGG16:** A pretrained deep convolutional architecture used for pneumonia classification.

Transfer learning models are initially trained with frozen pretrained layers, followed by fine-tuning selected layers.

## Dataset

The project uses the Chest X-Ray Images (Pneumonia) dataset from Kaggle.

**Dataset:** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

The dataset contains two categories:

- NORMAL – Chest X-ray images without pneumonia.
- PNEUMONIA – Chest X-ray images showing pneumonia.

### Dataset Distribution

| Dataset | Number of Images |
|---|---:|
| Training (after split) | 4,434 |
| Validation | 782 |
| Testing | 624 |
| Total | 5,840 |

The original training dataset is divided into 85% training and 15% validation data.

All images are resized to 224 × 224 pixels.

## Model Performance

The models are evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

### Test Results

| Model | Test Accuracy |
|---|---:|
| Custom CNN | 77% |
| MobileNetV2 | 88% |
| DenseNet121 | 86% |
| VGG16 | 91% |

**Best Performing Model:** VGG16

VGG16 achieved approximately 91% test accuracy and was selected as the best model based on its validation AUC of 0.9973.

## Project Workflow

1. Initialize TensorFlow and check GPU availability.
2. Configure Kaggle API authentication.
3. Download and extract the chest X-ray dataset.
4. Load and preprocess the image datasets.
5. Apply image augmentation and class weighting.
6. Build CNN and transfer learning architectures.
7. Train and fine-tune the models.
8. Evaluate and compare model performance.
9. Generate confusion matrices and ROC curves.
10. Select the best-performing model.
11. Upload a chest X-ray image and generate a prediction.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/PneumoVision.git
cd PneumoVision
```

### 2. Install Dependencies

```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn pillow kaggle
```

### 3. Configure Kaggle API

1. Create a Kaggle account.
2. Navigate to Account Settings.
3. Generate your Kaggle API token.
4. Upload the `kaggle.json` file when prompted by the notebook.

**Important:** Never upload your Kaggle API credentials to GitHub.

### 4. Run the Notebook

Open the project notebook using Google Colab.

Enable GPU acceleration through:

`Runtime → Change runtime type → T4 GPU`

Run the notebook cells sequentially to download the dataset, train the models, evaluate performance, and perform predictions.

## Prediction

The trained model accepts a chest X-ray image in JPG, JPEG, or PNG format.

The output includes:

- Predicted classification (NORMAL or PNEUMONIA).
- NORMAL probability.
- PNEUMONIA probability.
- Uploaded X-ray image visualization.

## Results and Visualization

The project generates the following visualizations:

- Training and validation accuracy curves.
- Training and validation loss curves.
- Model comparison charts.
- Confusion matrices.
- ROC curve comparison.

The evaluation results are saved in the `results` directory.

## Future Improvements

- Develop a web-based interface for image uploads and predictions.
- Integrate explainable AI techniques such as Grad-CAM.
- Explore additional pretrained architectures.
- Improve generalization using larger and more diverse datasets.
- Deploy the trained model through a REST API.

## Disclaimer

PneumoVision is an educational deep learning project developed for experimentation and academic purposes. Its predictions are not medical diagnoses and must not be used as a substitute for professional medical evaluation.

## Author

**Sushan Achar**

Information Science and Engineering  
NMAM Institute of Technology (NMAMIT)

---

⭐ If you find this project interesting, consider giving the repository a star!
