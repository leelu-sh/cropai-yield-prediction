"""
Crop Yield Prediction — Flask Web Application
Serves the trained ML model for interactive crop yield prediction.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ─── Load Model Artifacts ────────────────────────────────────────────────────
MODELS_DIR = 'models'

def load_artifacts():
    """Load model, encoders, and metadata at startup."""
    model_path = os.path.join(MODELS_DIR, 'crop_yield_model.pkl')
    encoder_path = os.path.join(MODELS_DIR, 'label_encoders.pkl')
    metadata_path = os.path.join(MODELS_DIR, 'model_metadata.json')
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(encoder_path, 'rb') as f:
        label_encoders = pickle.load(f)
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    return model, label_encoders, metadata

model, label_encoders, metadata = load_artifacts()

# Extract available options from encoders
CROP_TYPES = list(label_encoders['Crop_Type'].classes_)
SOIL_TYPES = list(label_encoders['Soil_Type'].classes_)

# Yield recommendations based on prediction
def get_recommendations(crop, predicted_yield, temp, humidity, rainfall, fertilizer):
    """Generate contextual recommendations based on prediction inputs."""
    recommendations = []
    
    if predicted_yield < 2.0:
        recommendations.append("[!] Low yield predicted. Consider reviewing soil health and nutrient levels.")
    elif predicted_yield > 5.0:
        recommendations.append("[*] Excellent yield potential! Maintain current environmental conditions.")
    
    if temp > 35:
        recommendations.append("[TEMP] High temperature detected. Consider shade structures or heat-resistant varieties.")
    elif temp < 12:
        recommendations.append("[TEMP] Low temperature. Consider greenhouse cultivation or cold-hardy varieties.")
    
    if humidity < 40:
        recommendations.append("[WATER] Low humidity. Implement irrigation and mulching to retain moisture.")
    elif humidity > 85:
        recommendations.append("[WATER] High humidity. Monitor for fungal diseases and ensure good ventilation.")
    
    if rainfall < 400:
        recommendations.append("[RAIN] Low rainfall area. Drip irrigation is recommended.")
    elif rainfall > 2000:
        recommendations.append("[RAIN] High rainfall. Ensure proper drainage to prevent waterlogging.")
    
    if fertilizer < 50:
        recommendations.append("[FERT] Low fertilizer usage. Consider soil testing for nutrient deficiency.")
    elif fertilizer > 250:
        recommendations.append("[FERT] High fertilizer usage. Monitor for over-fertilization and runoff.")
    
    if not recommendations:
        recommendations.append("[OK] Conditions look optimal. Continue monitoring regularly.")
    
    return recommendations


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Landing page with prediction form."""
    return render_template('index.html', 
                         crop_types=CROP_TYPES, 
                         soil_types=SOIL_TYPES)


@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction form submission."""
    try:
        # Get form data
        crop_type = request.form.get('crop_type')
        temperature = float(request.form.get('temperature'))
        humidity = float(request.form.get('humidity'))
        rainfall = float(request.form.get('rainfall'))
        soil_type = request.form.get('soil_type')
        fertilizer = float(request.form.get('fertilizer'))
        
        # Encode categorical features
        crop_encoded = label_encoders['Crop_Type'].transform([crop_type])[0]
        soil_encoded = label_encoders['Soil_Type'].transform([soil_type])[0]
        
        # Create interaction features (must match training)
        temp_x_humidity = temperature * humidity / 100
        rainfall_x_fertilizer = rainfall * fertilizer / 1000
        temp_x_rainfall = temperature * rainfall / 1000
        
        # Build feature array
        features = np.array([[
            crop_encoded,
            temperature,
            humidity,
            rainfall,
            soil_encoded,
            fertilizer,
            temp_x_humidity,
            rainfall_x_fertilizer,
            temp_x_rainfall,
        ]])
        
        # Predict
        prediction = model.predict(features)[0]
        prediction = round(max(0, prediction), 2)
        
        # Get recommendations
        recommendations = get_recommendations(
            crop_type, prediction, temperature, humidity, rainfall, fertilizer
        )
        
        return render_template('result.html',
                             prediction=prediction,
                             crop_type=crop_type,
                             temperature=temperature,
                             humidity=humidity,
                             rainfall=rainfall,
                             soil_type=soil_type,
                             fertilizer=fertilizer,
                             recommendations=recommendations)
    
    except Exception as e:
        return render_template('index.html',
                             crop_types=CROP_TYPES,
                             soil_types=SOIL_TYPES,
                             error=f"Prediction failed: {str(e)}")


@app.route('/dashboard')
def dashboard():
    """Model performance dashboard."""
    model_results = metadata.get('model_results', {})
    best_params = metadata.get('best_params', {})
    
    return render_template('dashboard.html',
                         model_results=model_results,
                         best_params=best_params)


@app.route('/about')
def about():
    """About the project."""
    return render_template('about.html')


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """REST API endpoint for predictions."""
    try:
        data = request.get_json()
        
        crop_encoded = label_encoders['Crop_Type'].transform([data['crop_type']])[0]
        soil_encoded = label_encoders['Soil_Type'].transform([data['soil_type']])[0]
        
        temp = float(data['temperature'])
        hum = float(data['humidity'])
        rain = float(data['rainfall'])
        fert = float(data['fertilizer'])
        
        features = np.array([[
            crop_encoded, temp, hum, rain, soil_encoded, fert,
            temp * hum / 100,
            rain * fert / 1000,
            temp * rain / 1000,
        ]])
        
        prediction = round(max(0, model.predict(features)[0]), 2)
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'unit': 'tons/ha',
        })
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


if __name__ == '__main__':
    print("[START] Crop Yield Prediction App Starting...")
    print(f"   Model: {metadata.get('model_type', 'Unknown')}")
    print(f"   Crops: {CROP_TYPES}")
    print(f"   Soils: {SOIL_TYPES}")
    app.run(debug=True, port=5000)
