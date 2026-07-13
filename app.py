import os
import requests
import streamlit as st

# --------------------------------------------------
# Configuration
# --------------------------------------------------

API_URL = os.getenv("CHURN_API_URL", "http://127.0.0.1:8000")

# Set Streamlit page config
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

def check_api_health():
    """
    Checks if the FastAPI backend is reachable.
    
    Returns:
        bool: True if the API is healthy, False otherwise.
    """
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.status_code == 200
    except requests.ConnectionError:
        return False

def call_predict_api(payload):
    """
    Sends customer features to the FastAPI /predict endpoint
    and returns the prediction result.
    
    Parameters:
        payload (dict): Customer features matching the API schema.
        
    Returns:
        dict: API response containing churn, churn_probability, confidence, message.
    """
    response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
    response.raise_for_status()
    return response.json()

def main():
    # Application Title and Description
    st.title("Customer Churn Prediction")
    st.write("Enter the customer details below to predict whether the customer is likely to churn.")
    
    # Setup sidebar metadata
    st.sidebar.header("Project Details")
    st.sidebar.markdown("**Project:** Customer Churn Prediction")
    st.sidebar.markdown("**Dataset:** Telco Customer Churn (Kaggle)")
    st.sidebar.markdown("---")
    st.sidebar.write("This app uses a Logistic Regression model to classify churn risks and aid targeted retention.")

    # API health status in sidebar
    if check_api_health():
        st.sidebar.success("🟢 API is online")
    else:
        st.sidebar.error("🔴 API is offline — start the API server first.")

    # Two columns for compact layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Demographics & Core Services")
        seniorcitizen = st.selectbox("Senior Citizen", ["No", "Yes"], key="seniorcitizen")
        partner = st.selectbox("Partner", ["No", "Yes"], key="partner")
        dependents = st.selectbox("Dependents", ["No", "Yes"], key="dependents")
        tenure = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=12, step=1, key="tenure")
        
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"], key="internet_service")
        
        # Interactive dependencies for online services based on internet service type
        if internet_service == "No":
            online_security = st.selectbox("Online Security", ["No internet service"], disabled=True, key="online_security")
            online_backup = st.selectbox("Online Backup", ["No internet service"], disabled=True, key="online_backup")
        else:
            online_security = st.selectbox("Online Security", ["No", "Yes"], key="online_security")
            online_backup = st.selectbox("Online Backup", ["No", "Yes"], key="online_backup")

    with col2:
        st.subheader("Internet Add-ons & Contract Details")
        
        if internet_service == "No":
            device_protection = st.selectbox("Device Protection", ["No internet service"], disabled=True, key="device_protection")
            tech_support = st.selectbox("Tech Support", ["No internet service"], disabled=True, key="tech_support")
            streaming_tv = st.selectbox("Streaming TV", ["No internet service"], disabled=True, key="streaming_tv")
            streaming_movies = st.selectbox("Streaming Movies", ["No internet service"], disabled=True, key="streaming_movies")
        else:
            device_protection = st.selectbox("Device Protection", ["No", "Yes"], key="device_protection")
            tech_support = st.selectbox("Tech Support", ["No", "Yes"], key="tech_support")
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes"], key="streaming_tv")
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes"], key="streaming_movies")
            
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="contract")
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"], key="paperless_billing")
        payment_method = st.selectbox(
            "Payment Method", 
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], 
            key="payment_method"
        )
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0, step=1.0, key="monthly_charges")

    # Display actions in a row
    st.markdown("---")
    act_col1, act_col2 = st.columns(2)
    
    predict_clicked = act_col1.button("Predict Churn", type="primary")
    reset_clicked = act_col2.button("Reset")

    if reset_clicked:
        # Clear Streamlit session state keys to reset widgets
        st.session_state.clear()
        st.rerun()

    if predict_clicked:
        # Build the payload matching the FastAPI ChurnFeatures schema
        payload = {
            "seniorcitizen": seniorcitizen,
            "partner": partner,
            "dependents": dependents,
            "tenure": tenure,
            "internetservice": internet_service,
            "onlinesecurity": online_security,
            "onlinebackup": online_backup,
            "deviceprotection": device_protection,
            "techsupport": tech_support,
            "streamingtv": streaming_tv,
            "streamingmovies": streaming_movies,
            "contract": contract,
            "paperlessbilling": paperless_billing,
            "paymentmethod": payment_method,
            "monthlycharges": monthly_charges
        }
        
        try:
            # Call the FastAPI prediction endpoint
            result = call_predict_api(payload)
            
            # Display results formatted based on prediction outcome
            st.subheader("Prediction Result")
            if result["churn"]:
                # Churn risk (Warning alert red)
                st.error(f"**Prediction: Churn**")
                st.markdown(f"Confidence score: **{result['confidence']:.2f}%** probability of leaving.")
            else:
                # No Churn (Success alert green)
                st.success(f"**Prediction: No Churn**")
                st.markdown(f"Confidence score: **{result['confidence']:.2f}%** probability of staying.")
                
        except requests.ConnectionError:
            st.error("Could not connect to the API. Please make sure the API server is running.")
        except requests.HTTPError as e:
            st.error(f"API returned an error: {e.response.json().get('detail', str(e))}")
        except Exception as e:
            st.error(f"Error during prediction: {e}")

if __name__ == "__main__":
    main()
