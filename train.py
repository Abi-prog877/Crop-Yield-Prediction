
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create artifacts folder
os.makedirs("artifacts", exist_ok=True)

# Load dataset
data = pd.read_csv("data/04_crop_yield.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# EDA
print("\nStatistical Summary:")
print(data.describe())

# Graph 1
plt.figure(figsize=(8, 5))
sns.histplot(data["yield_tonnes_hectare"], kde=True)
plt.title("Crop Yield Distribution")
plt.savefig("artifacts/yield_distribution.png")
plt.close()

# Graph 2
plt.figure(figsize=(8, 5))
sns.histplot(data["rainfall_mm"], kde=True)
plt.title("Rainfall Distribution")
plt.savefig("artifacts/rainfall_distribution.png")
plt.close()

# Graph 3
plt.figure(figsize=(9, 6))
sns.heatmap(data.select_dtypes(include="number").corr(),
            annot=True, cmap="coolwarm")
plt.title("Feature Correlation")
plt.savefig("artifacts/correlation.png")
plt.close()

# Graph 4
plt.figure(figsize=(8, 5))
sns.barplot(data=data, x="crop_type",
            y="yield_tonnes_hectare")
plt.title("Average Yield by Crop")
plt.savefig("artifacts/crop_yield.png")
plt.close()

print("\nEDA completed successfully!")

# Separate input and output
X = data.drop("yield_tonnes_hectare", axis=1)
y = data["yield_tonnes_hectare"]

# Identify columns
num_cols = X.select_dtypes(include="number").columns
cat_cols = X.select_dtypes(include="object").columns

# Preprocessing
num_process = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_process = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_process, num_cols),
    ("cat", cat_process, cat_cols)
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Four algorithms
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42
    ),
    "KNN": KNeighborsRegressor(n_neighbors=5)
}

results = []
best_score = float("inf")
best_model = None
best_name = ""

# Train and evaluate
for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    results.append([name, mae, rmse, r2])

    print("\nModel:", name)
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    if mae < best_score:
        best_score = mae
        best_model = pipeline
        best_name = name

# Save results
results_df = pd.DataFrame(
    results, columns=["Model", "MAE", "RMSE", "R2 Score"]
)

results_df.to_csv("artifacts/model_results.csv", index=False)

# Save best model
joblib.dump(best_model, "artifacts/best_model.pkl")

print("\nModel Comparison:")
print(results_df)

print("\nBest Model:", best_name)
print("Best model saved successfully!")
print("\nMachine Learning Training Completed!")
