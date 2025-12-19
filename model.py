import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# IRIS DATA
iris = load_iris()
X, y = iris.data, iris.target
model = RandomForestClassifier()
model.fit(X, y)

# DUmpy it
joblib.dump({"model": model, "targets": iris.target_names}, "model.joblib")
print("Model saved to model.joblib")