# ============================================
# 📌 Height Prediction using Decision Tree
# ============================================

# ----------- Import Required Libraries -----------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ----------- Upload Dataset (for Google Colab) -----------
from google.colab import files
uploaded = files.upload()

# ----------- Load Dataset -----------
dataset = pd.read_csv('dataset.csv')

# ----------- Dataset Overview -----------
print("Dataset Shape:", dataset.shape)   # Rows & Columns
print("\nFirst 5 Rows:\n", dataset.head())  # Preview dataset

# ----------- Split Dataset into Features (X) & Target (Y) -----------
# X -> Input (Age)
# Y -> Output (Height)
X = dataset.iloc[:, :-1].values
Y = dataset.iloc[:, -1].values

# ----------- Train-Test Split -----------
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.20, random_state=0
)

# ----------- Train Decision Tree Model -----------
from sklearn.tree import DecisionTreeRegressor

model = DecisionTreeRegressor()
model.fit(x_train, y_train)

# ----------- Visualization -----------
# Create smooth curve for prediction visualization
X_val = np.arange(min(x_train), max(x_train), 0.01)
X_val = X_val.reshape((len(X_val), 1))

# Plot actual data points
plt.scatter(x_train, y_train, color='green', label='Training Data')

# Plot model prediction line
plt.plot(X_val, model.predict(X_val), color='red', label='Model Prediction')

# Graph labels
plt.title('Height Prediction using Decision Tree')
plt.xlabel('Age')
plt.ylabel('Height')
plt.legend()
plt.show()

# ----------- Model Prediction -----------
ypred = model.predict(x_test)

# ----------- Model Evaluation -----------
from sklearn.metrics import r2_score, mean_squared_error

# Mean Squared Error
mse = mean_squared_error(y_test, ypred)

# Root Mean Squared Error
rmse = np.sqrt(mse)
print("Root Mean Squared Error (RMSE):", rmse)

# R2 Score
r2score = r2_score(y_test, ypred)
print("R2 Score:", r2score * 100)