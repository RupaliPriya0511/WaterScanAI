# Water Scan AI 💧

A comprehensive Machine Learning project for water potability classification using advanced preprocessing techniques, class balancing, hyperparameter optimization, and model versioning.

## 📋 Table of Contents

- [About the Project](#about-the-project)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [API Documentation](#api-documentation)
- [Contributing](#contributing)
- [License](#license)

## 🎯 About the Project

**Water Scan AI** is an intelligent machine learning system designed to classify water potability using state-of-the-art techniques. The project implements a comprehensive pipeline that includes data preprocessing, class balancing, hyperparameter optimization, and model versioning.

### Key Information

- **Project Name**: `water_scan_ai`
- **Version**: `1.0.1`
- **License**: `MIT`
- **Keywords**: `water-quality`, `machine-learning`, `classification`
- **Data Source**: [Water Quality Dataset](https://www.kaggle.com/datasets/adityakadiwal/water-potability/data) from Kaggle

## ✨ Features

### Core Functionality
- **Water Potability Classification**: Advanced ML models to determine water safety
- **Data Preprocessing**: Comprehensive data cleaning and feature engineering
- **Class Balancing**: SMOTE implementation for handling imbalanced datasets
- **Hyperparameter Optimization**: Automated tuning using Optuna
- **Model Versioning**: Complete experiment tracking and model management

### Technical Excellence
- **Modular Architecture**: Factory Method pattern for trainer creation
- **Design Patterns**: Facade pattern for logging, Singleton for registry management
- **Code Quality**: Automated formatting with Black, Ruff, and Isort
- **Testing**: Comprehensive test suite with pytest and coverage reporting
- **Documentation**: Auto-generated documentation with MkDocs

### User Interface
- **Streamlit Web App**: Interactive dashboard for data analysis and predictions
- **Real-time Predictions**: Instant water quality assessment
- **Visual Analytics**: Comprehensive charts and metrics visualization
- **User-friendly Interface**: Intuitive design for both technical and non-technical users

## 🛠 Technology Stack

### Core Dependencies
- **Python** `>=3.9, <4.0`
- **Streamlit** `>=1.28.0` - Web application framework
- **Pandas** `>=2.2.3` - Data manipulation and analysis
- **Scikit-learn** `>=1.6.1` - Machine learning algorithms
- **Optuna** `>=4.2.1` - Hyperparameter optimization
- **Imbalanced-learn** `>=0.0` - Class balancing techniques

### Visualization & Analysis
- **Seaborn** `>=0.13.2` - Statistical data visualization
- **Matplotlib** `>=3.7.0` - Plotting library
- **Plotly** - Interactive visualizations

### Development Tools
- **Git** - Version control
- **Poetry** - Dependency management
- **Pre-commit** - Code quality hooks
- **Pytest** - Testing framework

## 🚀 Installation

### Prerequisites

Before installing the project, ensure your environment meets these requirements:

- **Python** `>=3.9, <4.0`
- **Git** installed
- **Poetry** for dependency management (optional)

### Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/RupaliPriya0511/WaterScanAI.git
   cd WaterScanAI
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run app.py
   ```

### Alternative Installation with Poetry

1. **Install Poetry** (if not already installed)
   ```bash
   pip install poetry
   ```

2. **Configure Poetry**
   ```bash
   poetry config virtualenvs.in-project true
   ```

3. **Install dependencies**
   ```bash
   poetry install
   ```

4. **Run the application**
   ```bash
   poetry run streamlit run app.py
   ```

## 📖 Usage

### Web Application

1. **Start the Streamlit app**
   ```bash
   streamlit run app.py
   ```

2. **Access the dashboard**
   - Open your browser and navigate to `http://localhost:8501`
   - The application provides an interactive interface for:
     - Data exploration and visualization
     - Model training and evaluation
     - Real-time water quality predictions
     - Performance metrics and analysis

### Programmatic Usage

```python
from src.water_scan_main_simple import train_model, evaluate_model

# Load and preprocess data
df = load_and_clean_data('data/water_potability.csv')

# Train model
model = train_model(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)
```

## 📁 Project Structure

```
water_scan_ai/
├── app.py                          # Streamlit web application
├── requirements.txt                # Python dependencies
├── README.md                      # Project documentation
├── data/
│   └── water_potability.csv      # Dataset
├── src/
│   ├── water_scan_main.py        # Original main script
│   ├── water_scan_main_simple.py # Simplified version
│   └── mlflow_logger.py          # MLflow logging module
├── notebooks/                     # Jupyter notebooks
└── tests/                        # Test files
```

## 🔧 API Documentation

### Core Functions

#### `load_and_clean_data(data_path)`
Loads and preprocesses the water potability dataset.

**Parameters:**
- `data_path` (str): Path to the CSV file

**Returns:**
- `pandas.DataFrame`: Cleaned dataset

#### `train_model(X_train, y_train)`
Trains a Random Forest model with Optuna hyperparameter optimization.

**Parameters:**
- `X_train` (array): Training features
- `y_train` (array): Training labels

**Returns:**
- `RandomForestClassifier`: Trained model

#### `evaluate_model(model, X_test, y_test)`
Evaluates model performance using various metrics.

**Parameters:**
- `model`: Trained model
- `X_test` (array): Test features
- `y_test` (array): Test labels

**Returns:**
- `tuple`: (accuracy, classification_report)

## 🤝 Contributing

We welcome contributions to improve Water Scan AI! Please follow these guidelines:

1. **Fork the repository**
2. **Create a feature branch** (`git checkout -b feature/amazing-feature`)
3. **Commit your changes** (`git commit -m 'Add amazing feature'`)
4. **Push to the branch** (`git push origin feature/amazing-feature`)
5. **Open a Pull Request**

### Development Setup

1. **Install development dependencies**
   ```bash
   poetry install --with dev
   ```

2. **Set up pre-commit hooks**
   ```bash
   poetry run pre-commit install
   ```

3. **Run tests**
   ```bash
   poetry run pytest
   ```




If you encounter any issues or have questions:

1. **Check the documentation** for detailed guides
2. **Search existing issues** to see if your problem has been reported
3. **Create a new issue** with a clear description of the problem
4. **Include system information** and error messages when applicable

---

**Made with ❤️ for water quality assessment and public health**
