from flask import Flask, render_template, request, jsonify
import joblib
from utils.helpers import validate_input, preprocess_features
import os

os.chdir(os.path.dirname(__file__))

app = Flask(__name__)

model = joblib.load('models/crop_model.pkl')
scaler = joblib.load('models/scaler.pkl')
le = joblib.load('models/label_encoder.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.form
    is_valid, error = validate_input(data)
    if not is_valid:
        return render_template('result.html', error=error)
    features = [float(data['N']), float(data['P']), float(data['K']), float(data['temperature']), float(data['humidity']), float(data['ph']), float(data['rainfall'])]
    features_scaled = scaler.transform(preprocess_features(features))
    pred_proba = model.predict_proba(features_scaled)[0]
    top_indices = pred_proba.argsort()[-5:][::-1]  # Top 5 crops
    top_crops = le.inverse_transform(top_indices)
    top_probs = pred_proba[top_indices]
    top_results = list(zip(top_crops, top_probs))
    return render_template('result.html', top_results=top_results)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.json
    is_valid, error = validate_input(data)
    if not is_valid:
        return jsonify({'error': error}), 400
    features = [data['N'], data['P'], data['K'], data['temperature'], data['humidity'], data['ph'], data['rainfall']]
    features_scaled = scaler.transform(preprocess_features(features))
    pred = model.predict(features_scaled)
    crop = le.inverse_transform(pred)[0]
    return jsonify({'crop': crop})

if __name__ == '__main__':
    app.run(debug=True)