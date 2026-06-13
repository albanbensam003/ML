from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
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

# Plot each tree and save as image
for i, tree in enumerate(rf_clf.estimators_):
    print(f"Plotting Tree {i+1}")

    plt.figure(figsize=(12, 8))

    plot_tree(
        tree,
        feature_names=iris.feature_names,
        class_names=iris.target_names,
        filled=True
    )

    plt.savefig(f"tree_{i+1}.png")
    plt.close()

print("\nAll tree images saved successfully.")


model = RandomForestClassifier(n_estimators=10)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(y_pred)

final_metrics = accuracy_score(y_test, y_pred)

print(final_metrics)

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