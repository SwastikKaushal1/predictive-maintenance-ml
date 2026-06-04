# 🛠️ Predictive Maintenance AI

A powerful, optimized deep learning binary classification pipeline that predicts industrial machinery failures before they happen using real-time IoT sensor telemetry. Built using **TensorFlow** and **Scikit-Learn** to translate raw machine data into proactive business actions.

---

## ✨ Why This Project?

* ⚡ **Catches 90% of Failures**: Migrated from a rigid linear baseline to a flexible deep learning model to accurately flag critical operational risks.
* 🧠 **Smart Class Balancing**: Bypasses the trap of high "dummy accuracy" by implementing mathematical class weights to handle severe data imbalance (<4% failure events).
* 📉 **False Alarm Reduction**: Leveraged the Adam optimizer and feature scaling to double model precision, saving thousands in unnecessary maintenance inspection costs.
* 💡 **Explainable AI (XAI)**: Strips away the "black box" nature of neural networks by using model coefficient analysis to isolate the leading physical root causes of factory downtime.

---

## 🧩 Features

* 📊 **Automated Preprocessing**: Streamlined pipeline that automatically handles feature scaling, outlier stability, and text category encoding (One-Hot Encoding).
* 📈 **Advanced Evaluation Metrics**: Evaluates performance using Precision-Recall trade-offs and F1-score matrices rather than misleading baseline accuracy.
* 🤖 **Deep Learning Stack**: Stacks multiple dense layers with ReLU and Sigmoid activations to learn complex, non-linear relationships across multi-variable sensor inputs.

---

## 🚀 Setup & Execution

### 1. 📦 Local Installation

Clone this repository and set up a clean Python environment to run the notebook locally:

```bash
# Clone the repository
git clone [https://github.com/SwastikKaushal1/predictive-maintenance-ml.git](https://github.com/SwastikKaushal1/predictive-maintenance-ml.git)
cd predictive-maintenance-ml

# Activate virtual environment
python -m venv .venv

# On Windows:
.\.venv\Scripts\activate
# On Mac/Linux:
source .venv/bin/activate

# Install requirements
pip install -r requirements.txt

```

### 2. 📓 Running the Project

You can run the full training pipeline in your browser or locally:

* **Google Colab**: Click the "Open in Colab" badge at the top of the notebook file to launch with free GPU acceleration.
* **Local Jupyter**: Run `jupyter notebook` in your terminal and open the file.

---

## 💡 How It Works

1. **Data Ingestion**: The pipeline pulls the live **AI4I 2020 Predictive Maintenance Dataset** directly from the UCI ML Repository via a pandas stream.
2. **Feature Engineering**: Dropped non-predictive identifiers and future-leaking failure mode flags. Encoded product types and transformed features using `StandardScaler`.
3. **The Logic**:
* A balanced Logistic Regression establishes the baseline.
* The neural network calculates dynamic loss penalties using `compute_class_weight`.


4. **Output**: Spits out a granular classification report prioritizing **Recall** to protect multimillion-dollar factory floors.

---

## 📊 Model Performance Comparison

| Model Architecture | Recall (Catches Failures) | Precision (False Alarm Rate) | F1-Score (Overall Balance) |
| --- | --- | --- | --- |
| **Initial Baseline Linear Model** | 10% | 64% | 0.18 |
| **Balanced Baseline Linear Model** | 82% | 14% | 0.24 |
| **🏆 Multi-Layer Neural Network** | **90%** | **29%** | **0.44** |

---

## 💡 Key Business Insight

By extracting and analyzing the mathematical feature weights of our models, the system successfully flags which physical stress vectors create the highest statistical breakdown risks:

1. 🥇 **Torque [Nm]** (Weight: 2.41) – The primary leading indicator of systemic machine failure.
2. 🥈 **Air Temperature [K]** (Weight: 1.78) – Ambient heat stress heavily accelerates operational breakdown.
3. 🥉 **Rotational Speed [rpm]** (Weight: 1.73) – High rotational friction forms the final core mechanical threat.

---

## 🛠️ Technologies Used

[![Python](https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)  
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)  
[![Scikit-Learn](https://img.shields.io/badge/scikit_learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)  
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)  
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
---

## 👨‍💻 Author & Credits

Data & Project pipeline engineered by [Swastik Kaushal](https://github.com/SwastikKaushal1)


```
