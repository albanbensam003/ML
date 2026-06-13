import pandas as pd


X_data = pd.read_csv('X_HousePrice.csv')
X_data = X_data.set_index(['Unnamed: 0', 'Unnamed: 1'])
#X_data.info()
print(X_data)

# X_train = X_data.loc['train']
# X_test = X_data.loc['test']
#
# y_data = pd.read_csv('y_HousePrice.csv')
# y_data = y_data.set_index(['Unnamed: 0', 'Id'])
# y_data.info()
#
# y_train = y_data.loc['train']
# y_test = y_data.loc['test']
#
# y_train_log = np.log(y_train.copy()).squeeze()
# y_test_log = np.log(y_test.copy()).squeeze()