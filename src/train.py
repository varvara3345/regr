from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

def train_linear(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def train_decision_tree(X_train, y_train, random_state=42):
    model = DecisionTreeRegressor(random_state=random_state)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train, random_state=42, n_estimators=100):
    model = RandomForestRegressor(random_state=random_state, n_estimators=n_estimators)
    model.fit(X_train, y_train)
    return model
