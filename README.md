# Chest X-Ray Disease Detection System with GUI

## 📌 Project Overview

The **Chest X-Ray Disease Detection System** is a deep learning-based image classification application designed to identify three categories of chest conditions: **COVID-19, Pneumonia, and Normal**.

The project implements a custom Convolutional Neural Network (CNN) trained from scratch, without using pretrained models. It integrates image preprocessing, lung segmentation, multi-class classification, and a Tkinter-based graphical user interface (GUI) to provide an interactive image analysis experience.

The application allows users to upload chest X-ray images and view the predicted class along with its corresponding confidence score.

## 🎯 Key Features

- **Multi-Class Classification:** Classifies chest X-ray images into COVID-19, Pneumonia, and Normal categories.
- **Custom CNN Architecture:** Uses a CNN developed and trained from scratch without pretrained models.
- **Image Preprocessing:** Applies grayscale conversion, resizing, and normalization.
- **Lung Segmentation:** Incorporates lung segmentation as part of the image-processing workflow.
- **GUI-Based Interaction:** Provides an intuitive desktop interface using Tkinter.
- **Prediction Confidence:** Displays the predicted disease category and confidence score.
- **Class Imbalance Handling:** Uses class weights during model training.

## 📂 Dataset

**Dataset:** Chest X-Ray Images Dataset

**Classification Categories:**
- COVID-19
- Pneumonia
- Normal

**Dataset Configuration:**

| Parameter | Details |
|---|---|
| Image Dimensions | 256 × 256 |
| Training Split | 80% |
| Testing Split | 20% |
| Number of Classes | 3 |

**Dataset Source:**

Kumar, Sachin (2022). *Covid19-Pneumonia-Normal Chest X-Ray Images*. Mendeley Data, Version 1.

DOI: [10.17632/dvntn9yhd2.1](https://doi.org/10.17632/dvntn9yhd2.1)

## 🛠️ Image Preprocessing

The following preprocessing operations are applied to prepare the X-ray images for model training and prediction:

- Grayscale conversion.
- Image resizing to 256 × 256 pixels.
- Pixel normalization.
- Lung segmentation for image-region processing.

## 🧠 Deep Learning Model

A custom Convolutional Neural Network (CNN) is developed to extract relevant image features and perform multi-class classification.

**Model Architecture:**
- Convolutional (Conv2D) layers for feature extraction.
- MaxPooling layers for dimensionality reduction.
- Dense layers for classification.
- Dropout layers to help reduce overfitting.
- Softmax output layer for three-class prediction.

**Training Configuration:**

| Parameter | Configuration |
|---|---|
| Model | Custom CNN |
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Evaluation Metric | AUC |
| Class Imbalance | Class Weights |
| Pretrained Models | Not Used |

## 📊 Model Performance

The model achieved approximately **99% validation AUC** during evaluation.

- Validation AUC: Approximately 99%.
- Validation loss: Low during training.
- Evaluation: Validation and testing on unseen images.

*Note: Validation AUC is not equivalent to classification accuracy. Actual performance should also be evaluated using test-set accuracy, precision, recall, F1-score, and a confusion matrix.*

## 🖥️ Graphical User Interface (GUI)

The application includes a desktop GUI developed using Python's Tkinter library.

**GUI Functionalities:**
1. Upload a chest X-ray image.
2. Process the selected image.
3. Generate a model prediction.
4. Display the predicted category.
5. Show the corresponding confidence score.

The interface makes the model accessible through a simple visual interaction without requiring users to execute prediction scripts manually.

## ⚙️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow / Keras |
| Image Processing | OpenCV, NumPy |
| GUI Development | Tkinter |
| Model Architecture | Custom CNN |
| Visualization | Matplotlib |

## 🚀 Future Enhancements

- Improve model generalization using larger and more diverse datasets.
- Integrate Grad-CAM for visual model interpretability.
- Enhance lung segmentation and image-region analysis.
- Generate detailed classification reports.
- Develop a web-based interface for broader accessibility.

## ⚠️ Disclaimer

This project is developed for academic and research demonstration purposes only. It is not intended to replace professional medical diagnosis, clinical evaluation, or the judgment of qualified healthcare professionals. Model predictions should not be used independently for medical decisions.

## 👩‍💻 Developer

**Priyanka Hiremath**

GitHub: [Priyanka-Hiremath11](https://github.com/Priyanka-Hiremath11)

---

⭐ If you find this project interesting, consider giving the repository a star!
