import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from datetime import datetime
import os

# Load model and preprocessors
@st.cache_resource
def load_model_components():
    """Load trained model and preprocessors"""
    model = joblib.load('model/game_outcome_model.pkl')
    scaler = joblib.load('model/scaler.pkl')
    encoder = joblib.load('model/encoder.pkl')
    metadata = joblib.load('model/metadata.pkl')
    
    try:
        feature_importance = pd.read_csv('model/feature_importance.csv')
    except:
        feature_importance = None
    
    return model, scaler, encoder, metadata, feature_importance

def preprocess_input(input_data, scaler, encoder, metadata):
    """Preprocess user input for prediction"""
    numerical_cols = metadata['numerical_cols']
    categorical_cols = metadata['categorical_cols']
    
    # Create DataFrame from input
    df = pd.DataFrame([input_data])
    
    # Separate numerical and categorical features
    X_numerical = scaler.transform(df[numerical_cols])
    X_categorical = encoder.transform(df[categorical_cols])
    
    # Combine features
    X_processed = np.hstack([X_numerical, X_categorical])
    
    return X_processed

def save_prediction(team_1, team_2, sport, predicted_winner, confidence):
    """Save prediction to log file"""
    prediction_data = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'team_1': team_1,
        'team_2': team_2,
        'sport': sport,
        'predicted_winner': predicted_winner,
        'confidence': f"{confidence:.1f}%"
    }
    
    # Create predictions log file if it doesn't exist
    log_file = 'predictions_log.csv'
    if os.path.exists(log_file):
        log_df = pd.read_csv(log_file)
        log_df = pd.concat([log_df, pd.DataFrame([prediction_data])], ignore_index=True)
    else:
        log_df = pd.DataFrame([prediction_data])
    
    log_df.to_csv(log_file, index=False)

def main():
    st.set_page_config(page_title="🏆 Single Match Predictor", page_icon="🏆", layout="wide")
    
    st.title("🏆 Single Match Predictor")
    st.markdown("**Predict the outcome of any upcoming match using AI**")
    
    # Load model components
    try:
        model, scaler, encoder, metadata, feature_importance = load_model_components()
        st.success("✅ Model loaded successfully!")
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.stop()
    
    # Create input form
    with st.form("match_prediction_form"):
        st.subheader("📋 Match Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**🏅 Basic Info**")
            sport_type = st.selectbox("Sport Type", ['Football', 'Cricket', 'Tennis', 'Basketball', 'Hockey'])
            
            # Auto-generate team names based on sport
            sport_teams = {
                'Football': ['Arsenal', 'Chelsea', 'Liverpool', 'ManCity', 'ManUtd', 'Tottenham', 'Newcastle', 'Brighton'],
                'Cricket': ['India', 'Australia', 'England', 'Pakistan', 'SouthAfrica', 'NewZealand', 'WestIndies', 'Bangladesh'],
                'Tennis': ['Djokovic', 'Nadal', 'Federer', 'Alcaraz', 'Medvedev', 'Tsitsipas', 'Zverev', 'Rublev'],
                'Basketball': ['Lakers', 'Warriors', 'Celtics', 'Heat', 'Nets', 'Bucks', 'Nuggets', 'Suns'],
                'Hockey': ['Rangers', 'Bruins', 'Lightning', 'Avalanche', 'Oilers', 'Panthers', 'Stars', 'Kings']
            }
            
            available_teams = sport_teams[sport_type]
            team_1 = st.selectbox("Team 1", available_teams)
            team_2 = st.selectbox("Team 2", [t for t in available_teams if t != team_1])
            
            st.markdown("**🌤️ Match Conditions**")
            weather_condition = st.selectbox("Weather", ['Sunny', 'Rainy', 'Cloudy', 'Indoor'])
            venue_type = st.selectbox("Venue Type", ['Home', 'Away', 'Neutral'])
            tournament_level = st.selectbox("Tournament Level", ['International', 'National', 'Regional', 'Friendly'])
        
        with col2:
            st.markdown("**⚔️ Team Performance**")
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"**{team_1}**")
                team_1_rank = st.slider(f"{team_1} Rank", 1, 100, 25)
                team_1_form = st.slider(f"{team_1} Form", 0.0, 1.0, 0.7, 0.05)
                team_1_score_avg = st.number_input(f"{team_1} Score Avg", 0.0, 500.0, 100.0)
            
            with col_b:
                st.markdown(f"**{team_2}**")
                team_2_rank = st.slider(f"{team_2} Rank", 1, 100, 35)
                team_2_form = st.slider(f"{team_2} Form", 0.0, 1.0, 0.6, 0.05)
                team_2_score_avg = st.number_input(f"{team_2} Score Avg", 0.0, 500.0, 95.0)
            
            st.markdown("**🎮 Match Factors**")
            match_importance = st.slider("Match Importance", 1, 10, 7)
            audience_support = st.slider("Audience Support (%)", 0, 100, 75)
            player_injuries = st.slider("Player Injuries", 0, 5, 1)
        
        # Predict button
        submitted = st.form_submit_button("🔮 Predict Outcome", type="primary")
        
        if submitted:
            # Prepare input data
            input_data = {
                'sport_type': sport_type,
                'team_1_rank': team_1_rank,
                'team_2_rank': team_2_rank,
                'team_1_form': team_1_form,
                'team_2_form': team_2_form,
                'weather_condition': weather_condition,
                'venue_type': venue_type,
                'tournament_level': tournament_level,
                'match_importance': match_importance,
                'audience_support': audience_support,
                'player_injuries': player_injuries,
                'team_1_score_avg': team_1_score_avg,
                'team_2_score_avg': team_2_score_avg
            }
            
            try:
                # Make prediction
                X_processed = preprocess_input(input_data, scaler, encoder, metadata)
                prediction = model.predict(X_processed)[0]
                prediction_proba = model.predict_proba(X_processed)[0]
                confidence = max(prediction_proba) * 100
                
                # Display results
                st.subheader("🎯 Prediction Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if prediction == "Team 1":
                        winner = team_1
                        st.success(f"🏆 **{winner} Wins!**")
                        st.markdown(f"<div style='background-color: #28a745; padding: 20px; border-radius: 10px; text-align: center; color: white; font-size: 20px;'>Confidence: {confidence:.1f}%</div>", unsafe_allow_html=True)
                    else:
                        winner = team_2
                        st.info(f"🏆 **{winner} Wins!**")
                        st.markdown(f"<div style='background-color: #007bff; padding: 20px; border-radius: 10px; text-align: center; color: white; font-size: 20px;'>Confidence: {confidence:.1f}%</div>", unsafe_allow_html=True)
                    
                    # Prediction info
                    st.info(f"📅 Prediction made on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                    
                    # Save prediction
                    save_prediction(team_1, team_2, sport_type, winner, confidence)
                    st.success("💾 Prediction saved to log!")
                
                with col2:
                    # Probability chart
                    fig, ax = plt.subplots(figsize=(8, 6))
                    teams = [team_1, team_2]
                    probabilities = prediction_proba
                    colors = ['#28a745', '#007bff']
                    
                    bars = ax.bar(teams, probabilities, color=colors)
                    ax.set_ylabel('Win Probability')
                    ax.set_title('Match Outcome Prediction')
                    ax.set_ylim(0, 1)
                    
                    # Add percentage labels
                    for bar, prob in zip(bars, probabilities):
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                               f'{prob:.1%}', ha='center', va='bottom', fontweight='bold')
                    
                    st.pyplot(fig)
                
                # Feature importance (if available)
                if feature_importance is not None:
                    st.subheader("📊 Key Factors in This Prediction")
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    top_features = feature_importance.head(8)
                    
                    bars = ax.barh(top_features['feature'], top_features['importance'])
                    ax.set_xlabel('Importance Score')
                    ax.set_title('Top 8 Most Important Features')
                    ax.invert_yaxis()
                    
                    # Add value labels
                    for bar in bars:
                        width = bar.get_width()
                        ax.text(width + 0.001, bar.get_y() + bar.get_height()/2,
                               f'{width:.3f}', ha='left', va='center')
                    
                    st.pyplot(fig)
                
            except Exception as e:
                st.error(f"❌ Prediction error: {e}")
    
    # Show prediction history
    if os.path.exists('predictions_log.csv'):
        st.subheader("📈 Recent Predictions")
        log_df = pd.read_csv('predictions_log.csv')
        st.dataframe(log_df.tail(10), use_container_width=True)

if __name__ == "__main__":
    main()