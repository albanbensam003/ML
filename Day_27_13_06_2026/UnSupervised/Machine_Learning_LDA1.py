from sklearn.datasets import load_iris
import pandas as pd

iris = load_iris()

X = iris.data
y = iris.target

df = pd.DataFrame(X, columns=iris.feature_names)

print(df.head())

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

lda = LinearDiscriminantAnalysis(n_components=2)

X_lda = lda.fit_transform(X, y)

print(X_lda.shape)

import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))

for label in range(3):
    plt.scatter(
        X_lda[y == label, 0],
        X_lda[y == label, 1],
        label=iris.target_names[label]
    )

plt.xlabel("LD1")
plt.ylabel("LD2")
plt.title("LDA on Iris Dataset")
plt.legend()
plt.show()

feature_importance = pd.DataFrame(
    lda.scalings_,
    index=iris.feature_names,
    columns=['LD1', 'LD2']
)
print(feature_importance)