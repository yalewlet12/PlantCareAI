# 🌿 PlantCare AI – Tomato Leaf Disease Classification

**Academic Project**

PlantCare AI is an artificial intelligence-based web application designed to identify common tomato leaf diseases using deep learning and image classification.

The system allows users to upload a tomato leaf image and receive a predicted disease with its confidence score.

## 🚀 Features

- Upload tomato leaf images.
- Detect four common tomato leaf diseases.
- Display prediction results and confidence scores.
- Simple and user-friendly web interface.
- Deep learning model powered by TensorFlow/Keras.

## 🦠 Supported Diseases

1. Tomato Early Blight
2. Tomato Late Blight
3. Tomato Leaf Mold
4. Tomato Septoria Leaf Spot

## 🛠️ Technologies Used

- Python
- TensorFlow and Keras
- Flask
- HTML
- CSS
- JavaScript
- Pillow
- OpenCV

## 🧠 Machine Learning Model

The project uses a trained deep learning image classification model.

- Image size: 224 × 224 pixels
- Number of classes: 4
- Dataset: PlantVillage-derived tomato leaf images
- Model format: `.keras`

## 📁 Project Structure

```text
Plant_Disease_Classification/
│
├── app.py
├── compare_images.py
├── requirements.txt
│
├── model/
│   └── PlantDisease_Classification.keras
│
├── static/
│   └── style.css
│
├── templates/
│   └── index.html
│
├── test_model.py
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/yalewlet12/PlantCareAI.git
```

### 2. Open the project folder

```bash
cd PlantCareAI
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python app.py
```

### 7. Open in your browser

```text
http://127.0.0.1:5000
```

## 📸 How to Use

1. Open PlantCare AI.
2. Navigate to the disease detection section.
3. Upload a tomato leaf image.
4. Click the prediction button.
5. View the predicted disease and confidence score.

## ⚠️ Disclaimer

This project is developed for academic and educational purposes. Predictions are limited to the four trained disease classes and should not replace professional agricultural diagnosis.

## 🎓 Academic Project

**Project Name:** Plant Disease Classification

**Group:** Group 5

**Department:** Software Engineering

**Institution:** Injibara University

## 👨
