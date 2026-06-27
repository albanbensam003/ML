import pandas as pd
from sklearn.decomposition import PCA
from sklearn.datasets import load_iris

input_data = load_iris()

x = input_data.data

model = PCA(n_components=2)
components = model.fit_transform(x)

print("Comp",components)

final_df = pd.DataFrame(components,columns=["c1","c2"])
print(final_df)