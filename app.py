import gradio as gr
import pandas as pd
import joblib

# Load trained model and encoders
rf_model = joblib.load("random_forest_model.pkl")
encoders = joblib.load("encoders.pkl")

# Define features
label_cols = ['gender', 'region', 'income_level', 'subsidy_type', 'channel', 'wallet_activity_status']
num_cols = [
    'age', 'household_dependents', 'monthly_energy_consumption_kwh',
    'amount_ngn', 'wallet_balance_ngn',
    'days_since_last_transaction', 'avg_monthly_wallet_balance'
]
all_features = num_cols + label_cols

# --- Prediction function ---
def predict_fraud(*inputs):
    # First part: numerical features
    user_num_inputs = dict(zip(num_cols, inputs[:len(num_cols)]))
    
    # Second part: categorical features
    user_cat_inputs = dict(zip(label_cols, inputs[len(num_cols):]))

    # Encode categorical inputs
    encoded_cat_inputs = {}
    for col in label_cols:
        le = encoders[col]
        encoded_cat_inputs[col] = le.transform([user_cat_inputs[col]])[0]

    # Prepare input for prediction
    input_dict = {**user_num_inputs, **encoded_cat_inputs}
    input_data = pd.DataFrame([input_dict])[all_features]

    # Prediction
    prediction = rf_model.predict(input_data)[0]
    probability = rf_model.predict_proba(input_data)[0][1] * 100

    if prediction == 1:
        return f"⚠️ Fraud Detected! (Fraud Probability = {probability:.2f}%)"
    else:
        return f"✅ Not Fraudulent (Fraud Probability = {probability:.2f}%)"


# --- Build Gradio Interface ---
num_inputs = [gr.Number(label=col, value=0.0) for col in num_cols]
cat_inputs = [
    gr.Dropdown(choices=list(encoders[col].classes_), label=col) for col in label_cols
]

iface = gr.Interface(
    fn=predict_fraud,
    inputs=num_inputs + cat_inputs,
    outputs=gr.Textbox(label="Prediction Result"),
    title="💳 Subsidy Fraud Detection App",
    description="This app predicts whether a transaction/beneficiary is **Fraudulent** or **Not Fraudulent**."
)

if __name__ == "__main__":
    iface.launch()
