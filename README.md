# Compressive-Strength-Predictor
# 🏗️ Concrete Compressive Strength Predictor

![App Interface](image_ee9279.png)

A machine learning application that predicts the compressive strength of concrete based on its ingredients and age. This project features a custom-built machine learning pipeline and a real-time interactive Graphical User Interface (GUI).

What makes this project special? **All algorithms—including a Neural Network, K-Nearest Neighbors (KNN), and Linear Regression—are built entirely from scratch using NumPy**, without relying on high-level ML libraries like Scikit-Learn or TensorFlow!

## ✨ Key Features

* **Interactive GUI**: A user-friendly desktop application built with Tkinter that updates predictions in real-time as you type.
* **Input Validation**: Automatically checks if ingredient quantities (e.g., water, cement, age) fall within safe and realistic engineering bounds.
* **Custom Machine Learning Models**:
  * **Neural Network**: A custom 2-layer network with gradient descent and custom activation functions.
  * **K-Nearest Neighbors (KNN)**: Custom distance calculation and sorting algorithm.
  * **Linear Regression**: Implemented via normal equations and pseudo-inverse matrices.
* **Ensemble Learning**: Combines the predictions of all three models (70% NN, 20% KNN, 10% LR) to deliver a highly accurate final prediction.
* **Performance Visualization**: Includes built-in Matplotlib integration to dynamically plot and compare the accuracy of all models against real test data.

## 📊 The Dataset

The model is trained on the renowned **Concrete Compressive Strength Dataset** from the UCI Machine Learning Repository. If the dataset (`concrete_data.csv`) is not found locally, the script automatically fetches it from the official UCI repository.

**Input Features (Ingredients in kg/m³ & Age in Days):**
1. Cement
2. Blast Furnace Slag
3. Fly Ash
4. Water
5. Superplasticizer
6. Coarse Aggregate
7. Fine Aggregate
8. Age (Days)

**Target Variable:**
* Compressive Strength (MPa)

## 🛠️ Technologies Used

* **Python 3.x**
* **NumPy**: For core mathematical operations, matrix multiplications, and building algorithms from scratch.
* **Pandas**: For data ingestion and preprocessing.
* **Matplotlib**: For plotting prediction accuracy graphs.
* **Tkinter**: For generating the desktop interface.

## 🚀 Getting Started

### Prerequisites

Ensure you have Python installed. Then, install the required dependencies:

```bash
pip install numpy pandas matplotlib
```
*(Note: `tkinter` and `os` are built into the standard Python library).*

### Running the App

Clone the repository and execute the main Python script:

```bash
git clone https://github.com/rubikscube05/Compressive-Strength-Predictor.git
cd Compressive-Strength-Predictor
python main_code.py
```

Upon running, the script will:
1. Download the dataset (if not already present).
2. Train the Linear Regression, KNN, and Neural Network models.
3. Display model evaluation metrics (RMSE, MAE, R2) in the terminal.
4. Launch the interactive Tkinter window for live predictions.

## 🧠 Under the Hood: The Ensemble Model

Instead of relying on a single algorithm, this predictor uses a weighted ensemble method to maximize accuracy. After normalizing the inputs, it calculates the strength using:

* **Neural Network (70% Weight)**: Captures complex, non-linear relationships.
* **K-Nearest Neighbors (20% Weight)**: Finds historical concrete recipes closest to your inputs.
* **Linear Regression (10% Weight)**: Provides a stable, baseline linear prediction.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/rubikscube05/Compressive-Strength-Predictor/issues) if you want to contribute.

## 📝 License

This project is open-source and available under the [MIT License](LICENSE).
