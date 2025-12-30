
import joblib
import os
import sys
import traceback

# Add 'server' to path so 'pipeline' module can be found
sys.path.append(os.path.join(os.getcwd(), 'server'))

path = r"server/prediction_objects/model_dt.joblib"
out_file = "server/tests/load_error.log"

try:
    with open(out_file, "w") as f:
        f.write(f"Attempting to load: {os.path.abspath(path)}\n")
        try:
            model = joblib.load(path)
            f.write("SUCCESS: Model loaded.\n")
        except Exception as e:
            f.write(f"FAILURE: {e}\n")
            f.write(traceback.format_exc())
            
        import sklearn
        f.write(f"Scikit-learn version: {sklearn.__version__}\n")

except Exception as main_e:
    print(f"Meta-crash: {main_e}")
