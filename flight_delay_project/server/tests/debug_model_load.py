
import joblib
import os
import sys

# Path to a model
path = r"c:\Users\lara2\Ambiente de Trabalho\MEIC\DS\Projeto\DS\flight_delay_project\server\prediction_objects\model_dt.joblib"

print(f"Attempting to load: {path}")

try:
    model = joblib.load(path)
    print("SUCCESS: Model loaded.")
    print(f"Type: {type(model)}")
except Exception as e:
    print(f"FAILURE: {e}")
    # Print detailed version info
    import sklearn
    print(f"Scikit-learn version: {sklearn.__version__}")
