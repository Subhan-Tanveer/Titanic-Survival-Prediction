import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import base64

# Page config to remove header
st.set_page_config(page_title="Titanic Survival Prediction", layout="wide")

# CSS to hide header and add background image
def add_bg_from_local(image_file):
    with open(image_file, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read())
    st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url(data:image/{"jpg"};base64,{encoded_string.decode()});
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }}
    
    /* Hide Streamlit header and toolbar */
    header[data-testid="stHeader"] {{
        display: none;
    }}
    
    .stApp > header {{
        display: none;
    }}
    
    .stApp {{
        margin-top: -80px;
    }}
    
    #MainMenu {{
        visibility: hidden;
    }}
    
    footer {{
        visibility: hidden;
    }}
    
    /* Style the main container */
    .main-container {{
        background-color: rgba(255, 255, 255, 0.9);
        padding: 2rem;
        border-radius: 10px;
        margin: 2rem auto;
        max-width: 800px;
    }}
    
    .prediction-result {{
        padding: 1rem;
        border-radius: 5px;
        text-align: center;
        font-size: 1.2rem;
        font-weight: bold;
        margin-top: 1rem;
    }}
    
    .survived {{
        background-color: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }}
    
    .not-survived {{
        background-color: #f8d7da;
        color: #721c24;
        border: 1px solid #f5c6cb;
    }}
    </style>
    """,
    unsafe_allow_html=True
    )

# Add background image
add_bg_from_local("0_awbekd-RK9TrISOn.jpg")

# Create and train a simple logistic regression model
@st.cache_data
def create_model():
    # Sample training data for demonstration
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic training data
    pclass = np.random.choice([1, 2, 3], n_samples, p=[0.2, 0.3, 0.5])
    sex = np.random.choice([0, 1], n_samples)  # 0: female, 1: male
    age = np.random.normal(30, 15, n_samples)
    age = np.clip(age, 0, 80)
    sibsp = np.random.poisson(0.5, n_samples)
    parch = np.random.poisson(0.4, n_samples)
    embarked = np.random.choice([0, 1, 2], n_samples, p=[0.1, 0.4, 0.5])  # 0: C, 1: Q, 2: S
    
    # Create survival target (simplified logic)
    survival_prob = (
        0.8 * (sex == 0) +  # Women more likely to survive
        0.3 * (pclass == 1) + 0.2 * (pclass == 2) +  # Higher class more likely
        0.1 * (age < 16) +  # Children more likely
        -0.1 * (sibsp + parch > 3)  # Large families less likely
    )
    survived = np.random.binomial(1, np.clip(survival_prob, 0.1, 0.9), n_samples)
    
    # Create feature matrix
    X = np.column_stack([pclass, sex, age, sibsp, parch, embarked])
    y = survived
    
    # Train model
    model = LogisticRegression(random_state=42)
    model.fit(X, y)
    
    return model

# Load model
model = create_model()

# Main app
st.markdown('<div class="main-container">', unsafe_allow_html=True)

st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details to predict survival probability")

# Input features
col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3], help="1 = First Class, 2 = Second Class, 3 = Third Class")
    sex = st.selectbox("Sex", ["Female", "Male"])
    age = st.slider("Age", 0, 80, 30)

with col2:
    sibsp = st.number_input("Siblings/Spouses Aboard", 0, 10, 0)
    parch = st.number_input("Parents/Children Aboard", 0, 10, 0)
    embarked = st.selectbox("Port of Embarkation", ["Cherbourg", "Queenstown", "Southampton"])

# Convert inputs to model format
sex_encoded = 0 if sex == "Female" else 1
embarked_encoded = {"Cherbourg": 0, "Queenstown": 1, "Southampton": 2}[embarked]

# Prediction
if st.button("Predict Survival", type="primary"):
    # Prepare input data
    input_data = np.array([[pclass, sex_encoded, age, sibsp, parch, embarked_encoded]])
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    
    # Display result
    if prediction == 1:
        st.markdown(
            f'<div class="prediction-result survived">✅ SURVIVED<br>Survival Probability: {probability[1]:.2%}</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="prediction-result not-survived">❌ NOT SURVIVED<br>Survival Probability: {probability[1]:.2%}</div>',
            unsafe_allow_html=True
        )

st.markdown('</div>', unsafe_allow_html=True)