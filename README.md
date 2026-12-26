# 🌾 Crop Yield Prediction Using Machine Learning

## 📌 Project Overview

Crop Yield Prediction is a Machine Learning project that predicts agricultural crop yield based on different agricultural conditions such as rainfall, temperature, soil nutrients, irrigation, crop type, and region.

The project uses multiple Machine Learning algorithms to compare prediction performance and provides an interactive web application using Streamlit.

## 🎯 Project Objectives

- Predict crop yield using agricultural data.
- Understand the relationship between soil and weather conditions and crop production.
- Compare different Machine Learning algorithms.
- Develop an interactive web application for crop yield prediction.

## ✨ Features

- Predict crop yield in tonnes per hectare.
- Select different crop types and regions.
- Enter rainfall, temperature, and soil nutrient values.
- Compare Machine Learning model performance.
- Display model comparison results and graphs.
- Simple and user-friendly Streamlit interface.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| Streamlit | Web application |
| Joblib | Model saving and loading |

## 📊 Dataset Description

The project uses a dataset containing **4,000 records and 9 columns**.

Important features include:

- Region
- Crop Type
- Rainfall (mm)
- Temperature (°C)
- Soil Nitrogen
- Soil Phosphorus
- Soil Potassium
- Irrigation Hours per Week
- Crop Yield (tonnes/hectare)

The dataset contains five crop types: Wheat, Rice, Maize, Cotton, and Millet.

**Note:** This project uses a synthetic dataset for educational and demonstration purposes.

## 🤖 Machine Learning Algorithms

The following algorithms are used:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. K-Nearest Neighbors (KNN)

## 📈 Model Performance

The models are evaluated using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R² Score.

| Algorithm | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 0.3052 | 0.3803 | 0.7935 |
| Decision Tree | 0.4302 | 0.5486 | 0.5703 |
| Random Forest | 0.3184 | 0.3945 | 0.7777 |
| KNN | 0.3597 | 0.4530 | 0.7070 |

**Best Model: Linear Regression**

Linear Regression achieved the lowest MAE of 0.3052 and an R² score of 0.7935 (approximately 79.35%).

## 📁 Project Structure

```text
Crop_Yield_Prediction/
│
├── artifacts/
│   ├── best_model.pkl
│   ├── correlation.png
│   ├── crop_yield.png
│   ├── model_results.csv
│   ├── rainfall_distribution.png
│   └── yield_distribution.png
│
├── data/
│   └── 04_crop_yield.csv
│
├── train.py
├── app.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/Abi-prog877/Crop-Yield-Prediction.git
```

### Step 2: Open the Project Folder

```bash
cd Crop-Yield-Prediction
```

### Step 3: Install Required Libraries

```bash
python -m pip install -r requirements.txt
```

### Step 4: Train the Machine Learning Models

```bash
python train.py
```

### Step 5: Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## 🔮 Future Enhancements

- Use real-world agricultural datasets.
- Add more crop varieties.
- Integrate real-time weather information.
- Improve prediction accuracy with additional features.
- Deploy the application online.

## 👨‍💻 Author

**Abishek**

GitHub: [Abi-prog877](https://github.com/Abi-prog877)

## 📄 License

This project is created for educational purposes.

---

⭐ If you find this project useful, consider giving this repository a star!
