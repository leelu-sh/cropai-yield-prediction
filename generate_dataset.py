"""
Crop Yield Prediction — Dataset Generator
Generates a realistic synthetic dataset of crop yields with environmental factors.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

# ─── Configuration ───────────────────────────────────────────────────────────
NUM_SAMPLES = 5000

CROP_TYPES = ['Wheat', 'Rice', 'Corn', 'Soybean', 'Barley']
SOIL_TYPES = ['Clay', 'Sandy', 'Loam', 'Silt', 'Black']

# Realistic ranges per crop: (temp_min, temp_max, optimal_temp, base_yield)
CROP_PROFILES = {
    'Wheat':   {'temp': (10, 30), 'optimal_temp': 20, 'base_yield': 3.5,  'water_need': 500},
    'Rice':    {'temp': (20, 40), 'optimal_temp': 30, 'base_yield': 4.5,  'water_need': 1200},
    'Corn':    {'temp': (15, 35), 'optimal_temp': 25, 'base_yield': 5.0,  'water_need': 700},
    'Soybean': {'temp': (18, 35), 'optimal_temp': 27, 'base_yield': 2.5,  'water_need': 600},
    'Barley':  {'temp': (8, 28),  'optimal_temp': 18, 'base_yield': 3.0,  'water_need': 400},
}

# Soil quality multipliers
SOIL_QUALITY = {
    'Clay':  0.85,
    'Sandy': 0.75,
    'Loam':  1.15,
    'Silt':  1.05,
    'Black': 1.20,
}


def generate_yield(crop, temp, humidity, rainfall, soil, fertilizer):
    """Calculate realistic crop yield based on environmental factors."""
    profile = CROP_PROFILES[crop]
    
    # Temperature effect (Gaussian around optimal)
    temp_diff = abs(temp - profile['optimal_temp'])
    temp_factor = np.exp(-0.5 * (temp_diff / 8) ** 2)
    
    # Rainfall effect (diminishing returns, penalty for too much/little)
    optimal_rain = profile['water_need']
    rain_ratio = rainfall / optimal_rain
    rain_factor = 1.0 - 0.5 * (rain_ratio - 1.0) ** 2
    rain_factor = max(0.3, min(1.2, rain_factor))
    
    # Humidity effect (moderate influence)
    humidity_factor = 0.7 + 0.006 * humidity  # scales 0.88 to 1.27
    
    # Soil quality
    soil_factor = SOIL_QUALITY[soil]
    
    # Fertilizer effect (diminishing returns with logarithmic curve)
    fert_factor = 1.0 + 0.15 * np.log1p(fertilizer / 50)
    
    # Interaction terms
    temp_humidity_interaction = 1.0 + 0.05 * (temp * humidity / 1000 - 1.5)
    
    # Calculate yield
    base = profile['base_yield']
    yield_val = base * temp_factor * rain_factor * humidity_factor * soil_factor * fert_factor
    yield_val *= temp_humidity_interaction
    
    # Add realistic noise (±10%)
    noise = np.random.normal(0, 0.10 * yield_val)
    yield_val += noise
    
    return max(0.5, round(yield_val, 2))


def generate_dataset():
    """Generate the complete crop yield dataset."""
    records = []
    
    for _ in range(NUM_SAMPLES):
        crop = np.random.choice(CROP_TYPES)
        profile = CROP_PROFILES[crop]
        
        # Generate environmental factors with realistic distributions
        temp = round(np.random.uniform(*profile['temp']), 1)
        humidity = round(np.random.uniform(30, 95), 1)
        rainfall = round(np.random.uniform(200, 2500), 1)
        soil = np.random.choice(SOIL_TYPES)
        fertilizer = round(np.random.uniform(0, 300), 1)
        
        # Calculate yield
        crop_yield = generate_yield(crop, temp, humidity, rainfall, soil, fertilizer)
        
        records.append({
            'Crop_Type': crop,
            'Temperature_C': temp,
            'Humidity_Percent': humidity,
            'Rainfall_mm': rainfall,
            'Soil_Type': soil,
            'Fertilizer_Usage_kg_per_ha': fertilizer,
            'Yield_tons_per_ha': crop_yield,
        })
    
    df = pd.DataFrame(records)
    return df


def main():
    print("=" * 60)
    print("  CROP YIELD DATASET GENERATOR")
    print("=" * 60)
    
    # Generate dataset
    df = generate_dataset()
    
    # Create output directory
    os.makedirs('data', exist_ok=True)
    output_path = os.path.join('data', 'crop_data.csv')
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    # Summary statistics
    print(f"\n[OK] Dataset generated: {output_path}")
    print(f"   Rows: {len(df)}")
    print(f"   Columns: {list(df.columns)}")
    print(f"\n[STATS] Summary Statistics:")
    print(df.describe().round(2).to_string())
    print(f"\n[CROP] Crop Distribution:")
    print(df['Crop_Type'].value_counts().to_string())
    print(f"\n[SOIL] Soil Distribution:")
    print(df['Soil_Type'].value_counts().to_string())
    print(f"\n[YIELD] Yield by Crop:")
    print(df.groupby('Crop_Type')['Yield_tons_per_ha'].agg(['mean', 'std', 'min', 'max']).round(2).to_string())


if __name__ == '__main__':
    main()
