# 🌾 Crop Yield Prediction using Machine Learning

A Machine Learning web application that predicts crop yield based on agricultural and environmental factors such as state, crop type, rainfall, fertilizer usage, and pesticide usage.

---

## 🚀 Project Overview

This project uses a **Random Forest Regressor** with proper preprocessing techniques to estimate crop yield.

Key highlights:
- Log transformation applied to handle skewed target distribution
- ColumnTransformer for preprocessing
- OneHotEncoding for categorical features
- StandardScaler for numerical features
- Pipeline integration for production-ready modeling
- Streamlit-based interactive web interface

---

## 📊 Model Performance

- **R² Score:** 0.901
- **Mean Absolute Error (MAE):** 13.588

The high R² score indicates strong predictive capability on unseen data.

---

## 🧠 Machine Learning Workflow

1. Data Cleaning  
2. Handling Missing Values  
3. Dropping Data Leakage Columns (`Production`, `Crop_Year`)  
4. Log Transformation of Target (`Yield`)  
5. Train-Test Split  
6. Random Forest Training  
7. Model Evaluation  
8. Model Serialization using Joblib  
9. Deployment with Streamlit  

---

## 🛠 Tech Stack

- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- Streamlit  
- Joblib  

---

## 📂 Project Structure

```
Crop_Yield_Prediction/
│
├── data/
│   └── crop_yield.csv
│
├── model/
│   ├── crop_model.pkl
│   └── metrics.pkl
│
├── notebooks/
│   └── Crop Yield Prediction.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── train_model.py
│   └── predict.py
│
├── app.py
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run the Project

### 1️⃣ Install Dependencies

```
pip install -r requirements.txt
```

### 2️⃣ Train the Model

```
python src/train_model.py
```

### 3️⃣ Run the Web App

```
python -m streamlit run app.py
```

---

## 🌱 Features of the Web App

- User-friendly interface  
- Dropdown selection for State, Crop, and Season  
- Input hints for better usability  
- Real-time prediction  
- Model performance displayed in sidebar  

---

## 📌 Future Improvements

- Hyperparameter tuning  
- Cross-validation  
- Feature importance visualization  
- Cloud deployment  
- Adding confidence intervals  

---

## 👨‍💻 Author

This project demonstrates:
- Data preprocessing  
- Feature engineering  
- Model optimization  
- Production-level ML pipeline  
- Deployment readiness  