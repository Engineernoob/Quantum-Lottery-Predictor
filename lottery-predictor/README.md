# 🎲 Quantum Lottery Predictor 🔮

A cutting-edge demonstration project combining **Machine Learning** and **Quantum Computing** for lottery number analysis. This educational tool showcases RandomForest algorithms alongside Grover's quantum search algorithm in an interactive Streamlit web application.

> ⚠️ **Educational Purpose Only**: This is a demonstration of ML/Quantum concepts. Lottery numbers are truly random and cannot be predicted. Do not use for actual gambling.

## 🌟 Features

### 🤖 Machine Learning Module
- **RandomForest Classification** for lottery number prediction
- **Feature Engineering** from historical lottery patterns
- **Multi-Model Architecture** (separate models for each position)
- **Confidence Scoring** and accuracy metrics
- **Cross-Validation** for model assessment

### ⚛️ Quantum Computing Demo
- **Grover's Algorithm** implementation using Qiskit
- **Quantum Search** with quadratic speedup demonstration
- **Interactive Visualizations** of quantum states
- **Comparison** with classical random search
- **Educational Explanations** of quantum principles

### 🌐 Web Application
- **Interactive Streamlit Dashboard**
- **Real-time Predictions** and quantum simulations
- **Data Upload** for custom lottery datasets
- **Visual Analytics** and probability distributions
- **Responsive Design** with custom CSS styling

## 📁 Project Structure

```
lottery-predictor/
├── app.py                 # Main Streamlit web application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── data/                 # Data directory
│   └── powerball_results.csv  # Sample lottery data
├── src/                  # Source code modules
│   ├── data_pipeline.py  # Data processing and feature engineering
│   ├── ml_model.py       # Machine learning models
│   └── quantum_demo.py   # Quantum computing demonstrations
├── models/               # Trained model storage
└── notebooks/            # Jupyter notebooks for development
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd lottery-predictor
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run app.py
   ```

4. **Open in browser**
   - The app will automatically open at `http://localhost:8501`

### Alternative: Run Individual Modules

Test individual components:

```bash
# Test data pipeline
cd src
python data_pipeline.py

# Test ML model
python ml_model.py

# Test quantum demo
python quantum_demo.py
```

## 📊 Usage Guide

### 1. Data Upload
- Use the sidebar to upload your own lottery CSV data
- Or use the built-in sample data for testing
- Supported format: Date, Num1, Num2, Num3, Num4, Num5, Powerball

### 2. ML Predictions
- Navigate to "🤖 ML Predictions" page
- Configure lookback periods and model parameters
- Click "Train & Predict" to generate ML-based predictions
- View confidence scores and accuracy metrics

### 3. Quantum Demo
- Go to "⚛️ Quantum Demo" page
- Adjust quantum parameters (search space, shots)
- Run Grover's Algorithm demonstration
- Observe quantum vs classical performance

### 4. Data Analysis
- Visit "📊 Data Analysis" for dataset insights
- View frequency distributions and time series
- Explore statistical patterns in historical data

## 🧠 Technical Deep Dive

### Machine Learning Architecture

The ML component uses a sophisticated multi-model approach:

```python
# Separate RandomForest for each number position
main_number_models = {
    'pos_1': RandomForestClassifier(...),
    'pos_2': RandomForestClassifier(...),
    # ... for each position
}
powerball_model = RandomForestClassifier(...)
```

**Features Include:**
- Historical number sequences (sliding window)
- Statistical measures (mean, std dev)
- Frequency analysis of recent draws
- Position-specific patterns

### Quantum Computing Implementation

Grover's Algorithm implementation:

```python
# Core quantum circuit
def grovers_algorithm(search_space, marked_items):
    # 1. Initialize superposition
    circuit.h(range(n_qubits))
    
    # 2. Apply Grover iterations
    for i in range(optimal_iterations):
        circuit.append(oracle, qubits)      # Mark target
        circuit.append(diffusion, qubits)   # Amplify amplitude
    
    # 3. Measure results
    circuit.measure_all()
```

**Quantum Advantage:**
- Classical search: O(N) complexity
- Grover's search: O(√N) complexity
- Demonstrates quadratic speedup

## 📈 Performance Metrics

### ML Model Performance
- **Main Numbers**: Typically 5-15% accuracy per position
- **Powerball**: Usually 4-8% accuracy (1/26 = 3.8% baseline)
- **Feature Importance**: Shows which patterns matter most

### Quantum Demo Results
- **Success Probability**: Depends on search space and marked items
- **Quantum Advantage**: Typically 2-4x better than random
- **Iteration Efficiency**: Uses optimal number of Grover iterations

## 🔧 Configuration Options

### Streamlit App Settings
- **Data Source**: Upload CSV or use sample data
- **ML Parameters**: Lookback periods, tree count, confidence thresholds
- **Quantum Parameters**: Search space size, quantum shots, marked items

### Environment Variables
```bash
# Optional: Set quantum backend
export QISKIT_BACKEND=qasm_simulator

# Optional: Set data directory
export LOTTERY_DATA_DIR=/path/to/data
```

## 🤝 Contributing

This is an educational demonstration project. Contributions welcome for:

- Additional ML algorithms (Neural Networks, XGBoost)
- More quantum algorithms (QAOA, VQE applications)
- Enhanced visualizations
- Performance optimizations
- Documentation improvements

### Development Setup
```bash
# Clone repository
git clone <repo-url>
cd lottery-predictor

# Install development dependencies
pip install -r requirements.txt
pip install pytest jupyter

# Run tests
pytest

# Start development server
streamlit run app.py --server.runOnSave true
```

## 📚 Educational Resources

### Machine Learning Concepts
- **Feature Engineering**: Creating predictive features from time series
- **Random Forest**: Ensemble learning with decision trees  
- **Cross-Validation**: Model evaluation techniques
- **Multi-Output Classification**: Predicting multiple targets

### Quantum Computing Concepts
- **Superposition**: Quantum states existing in multiple states simultaneously
- **Grover's Algorithm**: Quantum search with quadratic speedup
- **Quantum Circuits**: Building blocks of quantum algorithms
- **Measurement**: Collapsing quantum states to classical outcomes

### Useful Links
- [Qiskit Documentation](https://qiskit.org/documentation/)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Grover's Algorithm Explained](https://qiskit.org/textbook/ch-algorithms/grover.html)

## ⚠️ Important Disclaimers

### Lottery Prediction Reality
- **Truly Random**: Lottery numbers are cryptographically random
- **No Patterns**: Historical results do not influence future draws  
- **Mathematical Impossibility**: No algorithm can predict random numbers
- **Educational Only**: This project demonstrates computational concepts

### Responsible Use
- **Do not gamble** based on these predictions
- **Understand randomness** and probability theory
- **Use for learning** ML and quantum computing concepts
- **Appreciate the technology** rather than seeking profits

## 📄 License

This project is provided for educational purposes. Please check the license file for specific terms and conditions.

## 🙋‍♂️ Support & Questions

For questions about the implementation or educational content:

1. Check the "About" page in the Streamlit app
2. Review the source code comments
3. Consult the Qiskit and Scikit-learn documentation
4. Consider this a learning exercise in advanced computing concepts

---

**Remember**: This tool demonstrates computational techniques but cannot predict lottery numbers. Enjoy exploring ML and quantum computing concepts! 🚀⚛️🎲