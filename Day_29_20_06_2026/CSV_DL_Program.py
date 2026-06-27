import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load CSV dataset
df = pd.read_csv("Mail_Customers.csv") # Example: predict customer churn
# Dataset format: columns like age, tenure, monthly_charges, total_charges, churn (0/1)

df.drop(columns=["","",""],axis = 1)

# 2. Separate features (X) and target (y)
X = df.drop("Age", axis=1).values
y = df["Age"].values

# 3. Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)