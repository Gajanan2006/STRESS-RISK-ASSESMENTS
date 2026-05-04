from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import json
import os

app = Flask(__name__)

BEST_MODEL_PATH = "best_model.pkl"
ENCODERS_PATH = "label_encoders.pkl"
FEATURES_PATH = "feature_columns.pkl"
METRICS_PATH = "model_metrics.json"

model = None
encoders = None
feature_columns = None

def load_resources():
    global model, encoders, feature_columns
    if os.path.exists(BEST_MODEL_PATH):
        model = joblib.load(BEST_MODEL_PATH)
    if os.path.exists(ENCODERS_PATH):
        encoders = joblib.load(ENCODERS_PATH)
    if os.path.exists(FEATURES_PATH):
        feature_columns = joblib.load(FEATURES_PATH)

load_resources()

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if model is None or encoders is None:
        load_resources()
    if model is None:
        return render_template("result.html", error="Model has not been trained yet. Please wait for train_models.py to complete.")

    try:
        data = request.form.to_dict()
        
        input_data = {}
        for col in feature_columns:
            # Ensure the feature is present in form submission
            val = data.get(col, "")
            input_data[col] = [val]
            
        df_input = pd.DataFrame(input_data)
        
        for col in feature_columns:
            if col in encoders:
                le = encoders[col]
                # To handle unexpected values, if an unseen dropdown option is somehow submitted, fallback to the first encoded class
                # but our frontend will restrict inputs using select elements.
                known_classes = list(le.classes_)
                val = df_input[col].iloc[0]
                if val not in known_classes:
                    val = known_classes[0] # fallback
                df_input[col] = le.transform([val])
                
        prediction = model.predict(df_input)[0]
        
        # Decode the target 'Growing_Stress' which was encoded during training
        # If 'Growing_Stress' encoder is in encoders dict, use it
        prediction_text = "Unknown"
        if 'Growing_Stress' in encoders:
            prediction_text = encoders['Growing_Stress'].inverse_transform([prediction])[0]
        else:
            prediction_text = "Yes" if prediction == 1 else "No"
            
        return render_template("result.html", prediction=prediction_text)

    except Exception as e:
        import traceback
        return render_template("result.html", error=str(e) + "\n" + traceback.format_exc())

@app.route("/dashboard", methods=["GET"])
def dashboard():
    metrics = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            metrics = json.load(f)
    return render_template("dashboard.html", metrics=metrics)

if __name__ == "__main__":
    app.run(debug=True)
