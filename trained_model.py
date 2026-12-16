from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

housing = fetch_california_housing(as_frame=True)

X = housing.data
y = housing.target

df = housing.frame
#print(df.head())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=23)

# scaling
model = Pipeline([
    ('Scaler', StandardScaler()),
    ('Regressor', KNeighborsRegressor(n_neighbors=5, p = 1, weights='distance'))

])

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print('r2-score: ',r2_score(y_test, y_pred))
print('mse: ', mean_squared_error(y_test, y_pred))


# Save
joblib.dump(model, 'housing_model.joblib')

print('Successful')