"""
Crop Yield Prediction — Model Training Pipeline
Trains and evaluates multiple ML models, selects the best, and saves artifacts.
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore')

# ─── Configuration ───────────────────────────────────────────────────────────
DATA_PATH = os.path.join('data', 'crop_data.csv')
MODELS_DIR = 'models'
STATIC_DIR = os.path.join('static', 'images')
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_and_preprocess(path):
    """Load CSV and encode categorical features."""
    print("[LOAD] Loading dataset...")
    df = pd.read_csv(path)
    print(f"   Shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}")
    print(f"   Missing values: {df.isnull().sum().sum()}")
    
    # Label encode categorical columns
    label_encoders = {}
    categorical_cols = ['Crop_Type', 'Soil_Type']
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col + '_Encoded'] = le.fit_transform(df[col])
        label_encoders[col] = le
        print(f"   Encoded {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    return df, label_encoders


def feature_engineering(df):
    """Create interaction features."""
    print("\n[ENG] Feature Engineering...")
    
    # Interaction terms
    df['Temp_x_Humidity'] = df['Temperature_C'] * df['Humidity_Percent'] / 100
    df['Rainfall_x_Fertilizer'] = df['Rainfall_mm'] * df['Fertilizer_Usage_kg_per_ha'] / 1000
    df['Temp_x_Rainfall'] = df['Temperature_C'] * df['Rainfall_mm'] / 1000
    
    feature_cols = [
        'Crop_Type_Encoded',
        'Temperature_C',
        'Humidity_Percent',
        'Rainfall_mm',
        'Soil_Type_Encoded',
        'Fertilizer_Usage_kg_per_ha',
        'Temp_x_Humidity',
        'Rainfall_x_Fertilizer',
        'Temp_x_Rainfall',
    ]
    
    target_col = 'Yield_tons_per_ha'
    
    X = df[feature_cols]
    y = df[target_col]
    
    print(f"   Features: {feature_cols}")
    print(f"   Target: {target_col}")
    print(f"   X shape: {X.shape}, y shape: {y.shape}")
    
    return X, y, feature_cols


def train_and_compare(X_train, X_test, y_train, y_test):
    """Train multiple models and compare performance."""
    print("\n[TRAIN] Training Models...")
    print("-" * 60)
    
    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(random_state=RANDOM_STATE),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=RANDOM_STATE),
    }
    
    results = {}
    trained_models = {}
    
    for name, model in models.items():
        print(f"\n   Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        # Cross-validation score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2', n_jobs=-1)
        
        results[name] = {
            'R2': round(r2, 4),
            'MAE': round(mae, 4),
            'RMSE': round(rmse, 4),
            'CV_Mean_R2': round(cv_scores.mean(), 4),
            'CV_Std_R2': round(cv_scores.std(), 4),
        }
        trained_models[name] = model
        
        print(f"   |-- R2:   {r2:.4f}")
        print(f"   |-- MAE:  {mae:.4f}")
        print(f"   |-- RMSE: {rmse:.4f}")
        print(f"   +-- CV R2 (5-fold): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    
    return results, trained_models


def hyperparameter_tuning(X_train, y_train):
    """Tune Random Forest hyperparameters with GridSearchCV."""
    print("\n[TUNE] Hyperparameter Tuning (Random Forest)...")
    
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
    }
    
    rf = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=3,
        scoring='r2',
        n_jobs=-1,
        verbose=0,
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"   Best Parameters: {grid_search.best_params_}")
    print(f"   Best CV R2: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, grid_search.best_params_


def generate_plots(best_model, X_test, y_test, feature_cols, results):
    """Generate evaluation plots and save as images."""
    os.makedirs(STATIC_DIR, exist_ok=True)
    
    sns.set_theme(style='darkgrid')
    plt.rcParams.update({
        'figure.facecolor': '#1a1a2e',
        'axes.facecolor': '#16213e',
        'text.color': '#e0e0e0',
        'axes.labelcolor': '#e0e0e0',
        'xtick.color': '#e0e0e0',
        'ytick.color': '#e0e0e0',
    })
    
    # 1. Feature Importance
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(feature_cols)))
        bars = ax.barh(
            range(len(feature_cols)),
            importances[indices],
            color=colors,
            edgecolor='white',
            linewidth=0.5,
        )
        ax.set_yticks(range(len(feature_cols)))
        ax.set_yticklabels([feature_cols[i].replace('_', ' ') for i in indices])
        ax.set_xlabel('Importance', fontsize=12)
        ax.set_title('Feature Importance (Random Forest)', fontsize=14, fontweight='bold', color='#00d4ff')
        ax.invert_yaxis()
        plt.tight_layout()
        plt.savefig(os.path.join(STATIC_DIR, 'feature_importance.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print("   [OK] Saved feature_importance.png")
    
    # 2. Actual vs Predicted
    y_pred = best_model.predict(X_test)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test, y_pred, alpha=0.4, s=15, c='#00d4ff', edgecolors='white', linewidths=0.3)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--', color='#ff6b6b', linewidth=2, label='Perfect Prediction')
    ax.set_xlabel('Actual Yield (tons/ha)', fontsize=12)
    ax.set_ylabel('Predicted Yield (tons/ha)', fontsize=12)
    ax.set_title('Actual vs Predicted Crop Yield', fontsize=14, fontweight='bold', color='#00d4ff')
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, 'actual_vs_predicted.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved actual_vs_predicted.png")
    
    # 3. Model Comparison
    model_names = list(results.keys())
    r2_scores = [results[m]['R2'] for m in model_names]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#ff6b6b', '#ffd93d', '#6bcb77', '#4d96ff']
    bars = ax.bar(model_names, r2_scores, color=colors, edgecolor='white', linewidth=0.5, width=0.6)
    
    for bar, score in zip(bars, r2_scores):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.005,
                f'{score:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11, color='#e0e0e0')
    
    ax.set_ylabel('R² Score', fontsize=12)
    ax.set_title('Model Comparison - R2 Score', fontsize=14, fontweight='bold', color='#00d4ff')
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, 'model_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved model_comparison.png")
    
    # 4. Residual Distribution
    residuals = y_test - y_pred
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(residuals, bins=50, color='#6bcb77', edgecolor='white', linewidth=0.5, alpha=0.8)
    ax.axvline(x=0, color='#ff6b6b', linestyle='--', linewidth=2)
    ax.set_xlabel('Residual (Actual - Predicted)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Residual Distribution', fontsize=14, fontweight='bold', color='#00d4ff')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR, 'residuals.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("   [OK] Saved residuals.png")


def save_artifacts(model, label_encoders, feature_cols, results, best_params):
    """Save model, encoders, and metadata."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Save model
    model_path = os.path.join(MODELS_DIR, 'crop_yield_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"   [OK] Model saved: {model_path}")
    
    # Save label encoders
    encoder_path = os.path.join(MODELS_DIR, 'label_encoders.pkl')
    with open(encoder_path, 'wb') as f:
        pickle.dump(label_encoders, f)
    print(f"   [OK] Encoders saved: {encoder_path}")
    
    # Save metadata
    metadata = {
        'feature_columns': feature_cols,
        'model_type': 'RandomForestRegressor',
        'best_params': best_params,
        'model_results': results,
    }
    metadata_path = os.path.join(MODELS_DIR, 'model_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"   [OK] Metadata saved: {metadata_path}")


def main():
    print("=" * 60)
    print("  CROP YIELD PREDICTION - MODEL TRAINING PIPELINE")
    print("=" * 60)
    
    # Step 1: Load & preprocess
    df, label_encoders = load_and_preprocess(DATA_PATH)
    
    # Step 2: Feature engineering
    X, y, feature_cols = feature_engineering(df)
    
    # Step 3: Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"\n[SPLIT] Train/Test Split:")
    print(f"   Train: {X_train.shape[0]} samples")
    print(f"   Test:  {X_test.shape[0]} samples")
    
    # Step 4: Train & compare models
    results, trained_models = train_and_compare(X_train, X_test, y_train, y_test)
    
    # Step 5: Hyperparameter tuning on Random Forest
    best_model, best_params = hyperparameter_tuning(X_train, y_train)
    
    # Evaluate tuned model
    y_pred = best_model.predict(X_test)
    tuned_r2 = r2_score(y_test, y_pred)
    tuned_mae = mean_absolute_error(y_test, y_pred)
    tuned_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    results['Random Forest (Tuned)'] = {
        'R2': round(tuned_r2, 4),
        'MAE': round(tuned_mae, 4),
        'RMSE': round(tuned_rmse, 4),
        'CV_Mean_R2': round(tuned_r2, 4),
        'CV_Std_R2': 0.0,
    }
    
    print(f"\n[BEST] Tuned Random Forest Results:")
    print(f"   |-- R2:   {tuned_r2:.4f}")
    print(f"   |-- MAE:  {tuned_mae:.4f}")
    print(f"   +-- RMSE: {tuned_rmse:.4f}")
    
    # Step 6: Generate plots
    print("\n[PLOT] Generating Visualizations...")
    generate_plots(best_model, X_test, y_test, feature_cols, results)
    
    # Step 7: Save artifacts
    print("\n[SAVE] Saving Artifacts...")
    save_artifacts(best_model, label_encoders, feature_cols, results, best_params)
    
    print("\n" + "=" * 60)
    print("  [DONE] TRAINING COMPLETE!")
    print("=" * 60)
    
    # Print final comparison table
    print("\n[RESULTS] Final Model Comparison:")
    print(f"{'Model':<30} {'R2':>8} {'MAE':>8} {'RMSE':>8}")
    print("-" * 56)
    for name, metrics in results.items():
        print(f"{name:<30} {metrics['R2']:>8.4f} {metrics['MAE']:>8.4f} {metrics['RMSE']:>8.4f}")


if __name__ == '__main__':
    main()
