import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE
import optuna
import os
import pickle
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Water Scan AI",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and cache the water potability dataset."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, 'data', 'water_potability.csv')
    df = pd.read_csv(data_path)
    return df

@st.cache_data
def preprocess_data(df):
    """Preprocess the data with caching."""
    # Handle missing values
    df_cleaned = df.fillna(df.median())
    
    # Split data
    X = df_cleaned.drop('Potability', axis=1)
    y = df_cleaned['Potability']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Apply SMOTE
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    
    return X_train_balanced, X_test, y_train_balanced, y_test

@st.cache_resource
def train_model(X_train, y_train, X_test, y_test):
    """Train the model with caching."""
    # Optimize hyperparameters
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 20),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
            'random_state': 42
        }
        
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        return accuracy_score(y_test, y_pred)
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=20)
    
    # Train final model
    best_model = RandomForestClassifier(**study.best_trial.params, random_state=42)
    best_model.fit(X_train, y_train)
    
    return best_model, study.best_trial.params, study.best_trial.value

def main():
    # Header
    st.markdown('<h1 class="main-header">💧 Water Scan AI</h1>', unsafe_allow_html=True)
    st.markdown("### Intelligent Water Potability Classification System")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Dashboard", "📊 Data Analysis", "🤖 Model Training", "🔮 Predictions", "📈 Results"]
    )
    
    # Load data
    with st.spinner("Loading data..."):
        df = load_data()
    
    if page == "🏠 Dashboard":
        show_dashboard(df)
    elif page == "📊 Data Analysis":
        show_data_analysis(df)
    elif page == "🤖 Model Training":
        show_model_training(df)
    elif page == "🔮 Predictions":
        show_predictions(df)
    elif page == "📈 Results":
        show_results(df)

def show_dashboard(df):
    """Show the main dashboard."""
    st.header("📊 Project Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Samples", f"{len(df):,}")
    
    with col2:
        st.metric("Features", f"{len(df.columns)-1}")
    
    with col3:
        potable_count = df['Potability'].sum()
        st.metric("Potable Samples", f"{potable_count:,}")
    
    with col4:
        non_potable_count = len(df) - potable_count
        st.metric("Non-Potable Samples", f"{non_potable_count:,}")
    
    # Data overview
    st.subheader("📋 Dataset Overview")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.dataframe(df.head(10), use_container_width=True)
    
    with col2:
        st.write("**Dataset Info:**")
        st.write(f"- Shape: {df.shape}")
        st.write(f"- Missing values: {df.isnull().sum().sum()}")
        st.write(f"- Target distribution:")
        st.write(df['Potability'].value_counts())
    
    # Target distribution chart
    st.subheader("🎯 Target Variable Distribution")
    
    fig = px.pie(
        values=df['Potability'].value_counts().values,
        names=['Non-Potable', 'Potable'],
        title="Water Potability Distribution",
        color_discrete_sequence=['#ff7f0e', '#2ca02c']
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

def show_data_analysis(df):
    """Show detailed data analysis."""
    st.header("📊 Exploratory Data Analysis")
    
    # Missing values analysis
    st.subheader("🔍 Missing Values Analysis")
    
    missing_data = df.isnull().sum()
    missing_percent = (missing_data / len(df)) * 100
    
    fig = px.bar(
        x=missing_data.index,
        y=missing_percent,
        title="Missing Values Percentage by Feature",
        labels={'x': 'Features', 'y': 'Missing Percentage (%)'}
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature distributions
    st.subheader("📈 Feature Distributions")
    
    features = df.columns[:-1]  # Exclude target
    selected_feature = st.selectbox("Select a feature to visualize:", features)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Histogram
        fig = px.histogram(
            df, 
            x=selected_feature,
            color='Potability',
            title=f"{selected_feature} Distribution by Potability",
            color_discrete_sequence=['#ff7f0e', '#2ca02c']
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Box plot
        fig = px.box(
            df,
            x='Potability',
            y=selected_feature,
            title=f"{selected_feature} Box Plot by Potability",
            color='Potability',
            color_discrete_sequence=['#ff7f0e', '#2ca02c']
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Correlation matrix
    st.subheader("🔗 Correlation Matrix")
    
    # Calculate correlation
    corr_matrix = df.corr()
    
    fig = px.imshow(
        corr_matrix,
        title="Feature Correlation Matrix",
        color_continuous_scale='RdBu',
        aspect="auto"
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

def show_model_training(df):
    """Show model training process."""
    st.header("🤖 Model Training")
    
    if st.button("🚀 Start Model Training", type="primary"):
        with st.spinner("Training model... This may take a few minutes."):
            # Preprocess data
            X_train, X_test, y_train, y_test = preprocess_data(df)
            
            # Train model
            model, best_params, best_accuracy = train_model(X_train, y_train, X_test, y_test)
            
            # Store results in session state
            st.session_state.model = model
            st.session_state.best_params = best_params
            st.session_state.best_accuracy = best_accuracy
            st.session_state.X_test = X_test
            st.session_state.y_test = y_test
            
            st.success("✅ Model training completed!")
        
        # Show results
        if 'model' in st.session_state:
            show_training_results()
    else:
        st.info("Click the button above to start model training.")

def show_training_results():
    """Show training results."""
    st.subheader("📊 Training Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Best Accuracy", f"{st.session_state.best_accuracy:.4f}")
        st.metric("Best Parameters", str(st.session_state.best_params))
    
    with col2:
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': st.session_state.X_test.columns,
            'importance': st.session_state.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        fig = px.bar(
            feature_importance.head(10),
            x='importance',
            y='feature',
            orientation='h',
            title="Top 10 Feature Importance"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Confusion matrix
    st.subheader("📈 Model Performance")
    
    y_pred = st.session_state.model.predict(st.session_state.X_test)
    
    # Create confusion matrix
    cm = confusion_matrix(st.session_state.y_test, y_pred)
    
    fig = px.imshow(
        cm,
        text_auto=True,
        aspect="auto",
        title="Confusion Matrix",
        labels=dict(x="Predicted", y="Actual"),
        color_continuous_scale='Blues'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Classification report
    st.subheader("📋 Classification Report")
    report = classification_report(st.session_state.y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df, use_container_width=True)

def show_predictions(df):
    """Show prediction interface."""
    st.header("🔮 Make Predictions")
    
    if 'model' not in st.session_state:
        st.warning("⚠️ Please train the model first in the 'Model Training' section.")
        return
    
    st.subheader("💧 Enter Water Quality Parameters")
    
    col1, col2 = st.columns(2)
    
    with col1:
        ph = st.slider("pH", 0.0, 14.0, 7.0, 0.1)
        hardness = st.slider("Hardness (mg/L)", 0.0, 500.0, 100.0, 1.0)
        solids = st.slider("Solids (ppm)", 0.0, 50000.0, 1000.0, 10.0)
        chloramines = st.slider("Chloramines (ppm)", 0.0, 20.0, 4.0, 0.1)
        sulfate = st.slider("Sulfate (mg/L)", 0.0, 1000.0, 200.0, 1.0)
    
    with col2:
        conductivity = st.slider("Conductivity (µS/cm)", 0.0, 2000.0, 400.0, 1.0)
        organic_carbon = st.slider("Organic Carbon (ppm)", 0.0, 30.0, 10.0, 0.1)
        trihalomethanes = st.slider("Trihalomethanes (µg/L)", 0.0, 200.0, 80.0, 1.0)
        turbidity = st.slider("Turbidity (NTU)", 0.0, 10.0, 4.0, 0.1)
    
    # Create input data
    input_data = pd.DataFrame({
        'ph': [ph],
        'Hardness': [hardness],
        'Solids': [solids],
        'Chloramines': [chloramines],
        'Sulfate': [sulfate],
        'Conductivity': [conductivity],
        'Organic_carbon': [organic_carbon],
        'Trihalomethanes': [trihalomethanes],
        'Turbidity': [turbidity]
    })
    
    if st.button("🔮 Predict Potability", type="primary"):
        # Make prediction
        prediction = st.session_state.model.predict(input_data)[0]
        probability = st.session_state.model.predict_proba(input_data)[0]
        
        st.subheader("🎯 Prediction Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.markdown('<div class="success-box">✅ <strong>POTABLE</strong><br>This water sample is predicted to be safe for drinking.</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="warning-box">⚠️ <strong>NON-POTABLE</strong><br>This water sample is predicted to be unsafe for drinking.</div>', unsafe_allow_html=True)
        
        with col2:
            st.metric("Confidence", f"{max(probability)*100:.1f}%")
            st.metric("Non-Potable Probability", f"{probability[0]*100:.1f}%")
            st.metric("Potable Probability", f"{probability[1]*100:.1f}%")
        
        # Show input parameters
        st.subheader("📋 Input Parameters")
        st.dataframe(input_data, use_container_width=True)

def show_results(df):
    """Show comprehensive results."""
    st.header("📈 Comprehensive Results")
    
    if 'model' not in st.session_state:
        st.warning("⚠️ Please train the model first in the 'Model Training' section.")
        return
    
    # Model performance metrics
    st.subheader("🎯 Model Performance Metrics")
    
    y_pred = st.session_state.model.predict(st.session_state.X_test)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", f"{st.session_state.best_accuracy:.4f}")
    
    with col2:
        precision = classification_report(st.session_state.y_test, y_pred, output_dict=True)['1']['precision']
        st.metric("Precision", f"{precision:.4f}")
    
    with col3:
        recall = classification_report(st.session_state.y_test, y_pred, output_dict=True)['1']['recall']
        st.metric("Recall", f"{recall:.4f}")
    
    with col4:
        f1 = classification_report(st.session_state.y_test, y_pred, output_dict=True)['1']['f1-score']
        st.metric("F1-Score", f"{f1:.4f}")
    
    # Feature importance visualization
    st.subheader("🔝 Feature Importance Analysis")
    
    feature_importance = pd.DataFrame({
        'feature': st.session_state.X_test.columns,
        'importance': st.session_state.model.feature_importances_
    }).sort_values('importance', ascending=True)
    
    fig = px.bar(
        feature_importance,
        x='importance',
        y='feature',
        orientation='h',
        title="Feature Importance for Water Potability Prediction",
        color='importance',
        color_continuous_scale='Blues'
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)
    
    # Model parameters
    st.subheader("⚙️ Best Model Parameters")
    st.json(st.session_state.best_params)

if __name__ == "__main__":
    main() 