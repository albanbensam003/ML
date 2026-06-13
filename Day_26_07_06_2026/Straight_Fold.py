from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.tree import plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix

import matplotlib
matplotlib.use("Agg")  # Avoid Tkinter GUI issues

import matplotlib.pyplot as plt

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest model
rf_clf = RandomForestClassifier(
    n_estimators=10,
    criterion="entropy",
    max_depth=3,
    random_state=42
)

rf_clf.fit(X_train, y_train)

# Model parameters
print("Parameters:")
print(rf_clf.get_params())

# Prediction
y_prediction = rf_clf.predict(X_test)

print("\nPredictions:")
print(y_prediction)

# Accuracy
accuracy = accuracy_score(y_test, y_prediction)
print("\nAccuracy:", accuracy)

# Number of trees
print("\nNumber of Trees:", len(rf_clf.estimators_))

print("\nAll tree images saved successfully.")


model = RandomForestClassifier(n_estimators=10)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(y_pred)

final_metrics = accuracy_score(y_test, y_pred)

print(final_metrics)

# Stratified K-Fold
skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Cross Validation
scores = cross_val_score(
    model,
    X,
    y,
    cv=skf,
    scoring="accuracy"
)

print("\nCross Validation Scores:")
print(scores)

print("\nMean Accuracy:")
print(scores.mean())

final_metrics1 = confusion_matrix(y_test, y_pred)

print(final_metrics1)

cross_val_scoring = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring='accuracy'
)

print(cross_val_scoring)