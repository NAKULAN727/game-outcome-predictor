import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib
import os

def load_and_inspect_data():
    """Load dataset and perform initial inspection"""
    print("Loading dataset...")
    df = pd.read_csv('data/sports_outcome_data.csv')
    
    print(f"Dataset shape: {df.shape}")
    print(f"Null values: {df.isnull().sum().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print("\nFirst 5 rows:")
    print(df.head())
    
    return df

def preprocess_data(df):
    """Preprocess the data with encoding and scaling"""
    print("\nPreprocessing data...")
    
    # Separate features and target
    X = df.drop(['match_winner', 'team_1', 'team_2'], axis=1)
    y = df['match_winner']
    
    # Identify categorical and numerical columns
    categorical_cols = ['sport_type', 'weather_condition', 'venue_type', 'tournament_level']
    numerical_cols = [col for col in X.columns if col not in categorical_cols]
    
    # One-hot encode categorical variables
    encoder = OneHotEncoder(drop='first', sparse_output=False)
    X_categorical = encoder.fit_transform(X[categorical_cols])
    categorical_feature_names = encoder.get_feature_names_out(categorical_cols)
    
    # Scale numerical variables
    scaler = StandardScaler()
    X_numerical = scaler.fit_transform(X[numerical_cols])
    
    # Combine processed features
    X_processed = np.hstack([X_numerical, X_categorical])
    feature_names = list(numerical_cols) + list(categorical_feature_names)
    
    print(f"Processed features shape: {X_processed.shape}")
    
    return X_processed, y, scaler, encoder, feature_names, numerical_cols, categorical_cols

def train_model(X, y, feature_names):
    """Train and optimize Random Forest model"""
    print("\nTraining Random Forest model...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Define parameter grid for tuning
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 15, None],
        'min_samples_split': [2, 5]
    }
    
    # Grid search with cross-validation
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    # Best model
    best_model = grid_search.best_estimator_
    print(f"Best parameters: {grid_search.best_params_}")
    
    # Cross-validation scores
    cv_scores = cross_val_score(best_model, X_train, y_train, cv=5)
    print(f"Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Predictions
    y_pred = best_model.predict(X_test)
    
    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label='Team 1')
    recall = recall_score(y_test, y_pred, pos_label='Team 1')
    f1 = f1_score(y_test, y_pred, pos_label='Team 1')
    
    print(f"\nModel Evaluation:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\nTop 10 Feature Importances:")
    print(feature_importance.head(10))
    
    return best_model, feature_importance

def save_model_and_preprocessors(model, scaler, encoder, feature_names, numerical_cols, categorical_cols):
    """Save trained model and preprocessors"""
    print("\nSaving model and preprocessors...")
    
    # Create model directory if it doesn't exist
    os.makedirs('model', exist_ok=True)
    
    # Save model
    joblib.dump(model, 'model/game_outcome_model.pkl')
    
    # Save preprocessors and metadata
    joblib.dump(scaler, 'model/scaler.pkl')
    joblib.dump(encoder, 'model/encoder.pkl')
    joblib.dump({
        'feature_names': feature_names,
        'numerical_cols': numerical_cols,
        'categorical_cols': categorical_cols
    }, 'model/metadata.pkl')
    
    print("Model and preprocessors saved successfully!")

def main():
    """Main training pipeline"""
    # Load data
    df = load_and_inspect_data()
    
    # Preprocess data
    X_processed, y, scaler, encoder, feature_names, numerical_cols, categorical_cols = preprocess_data(df)
    
    # Train model
    model, feature_importance = train_model(X_processed, y, feature_names)
    
    # Save model and preprocessors
    save_model_and_preprocessors(model, scaler, encoder, feature_names, numerical_cols, categorical_cols)
    
    # Save feature importance for Streamlit app
    feature_importance.to_csv('model/feature_importance.csv', index=False)
    
    print("\nTraining completed successfully!")

if __name__ == "__main__":
    main()