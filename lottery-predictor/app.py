"""
Streamlit Web Application for Lottery Predictor
Combines ML predictions with quantum computing demonstrations
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from src.data_pipeline import LotteryDataPipeline, load_sample_data
    from src.ml_model import LotteryPredictor, generate_random_prediction
    from src.quantum_demo import QuantumLotteryDemo
except ImportError:
    from data_pipeline import LotteryDataPipeline, load_sample_data
    from ml_model import LotteryPredictor, generate_random_prediction
    from quantum_demo import QuantumLotteryDemo

# Page configuration
st.set_page_config(
    page_title="🎲 Quantum Lottery Predictor",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
    }
    .quantum-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
    }
    .metric-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .number-ball {
        display: inline-block;
        width: 50px;
        height: 50px;
        border-radius: 50%;
        background: linear-gradient(45deg, #FFD700, #FFA500);
        color: #000;
        text-align: center;
        line-height: 50px;
        font-weight: bold;
        margin: 5px;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .powerball {
        background: linear-gradient(45deg, #FF6B6B, #FF4757) !important;
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<h1 class="main-header">🎲 Quantum Lottery Predictor 🔮</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    <div style='text-align: center; margin-bottom: 2rem;'>
        <p style='font-size: 1.2rem; color: #666;'>
            Experience the power of Machine Learning and Quantum Computing for lottery predictions!
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/300x200/1f77b4/white?text=Quantum+Lottery", width=300)
        st.markdown("### 🎯 Navigation")
        
        # Check for programmatic navigation
        if 'navigate_to' in st.session_state:
            default_index = ["🏠 Home", "🤖 ML Predictions", "⚛️ Quantum Demo", "📊 Data Analysis", "ℹ️ About"].index(st.session_state.navigate_to)
            del st.session_state.navigate_to
        else:
            default_index = 0
            
        page = st.radio(
            "Choose your experience:",
            ["🏠 Home", "🤖 ML Predictions", "⚛️ Quantum Demo", "📊 Data Analysis", "ℹ️ About"],
            index=default_index
        )
        
        st.markdown("---")
        st.markdown("### 📁 Data Upload")
        uploaded_file = st.file_uploader(
            "Upload lottery data (CSV)",
            type=['csv'],
            help="Upload your own lottery data or use our sample data"
        )
        
        st.markdown("---")
        st.markdown("### ⚙️ Settings")
        use_sample_data = st.checkbox("Use Sample Data", value=True)
        quantum_shots = st.slider("Quantum Shots", 256, 2048, 1024)
        ml_confidence_threshold = st.slider("ML Confidence Threshold", 0.1, 0.9, 0.5)

    # Load data
    @st.cache_data
    def load_lottery_data(uploaded_file, use_sample):
        pipeline = LotteryDataPipeline()
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.sidebar.success(f"✅ Loaded {len(df)} records from uploaded file")
        elif use_sample:
            df = load_sample_data()
            st.sidebar.info(f"📊 Using sample data with {len(df)} records")
        else:
            # Try to load default data
            try:
                # Try to load merged dataset first, fallback to original
                df = pipeline.load_data("data/powerball_merged.csv")
                if df is None:
                    df = pipeline.load_data("data/powerball_results.csv")
                if df is None:
                    df = load_sample_data()
                    st.sidebar.warning("⚠️ Using sample data (default file not found)")
                else:
                    st.sidebar.success(f"✅ Loaded {len(df)} historical records")
            except:
                df = load_sample_data()
                st.sidebar.warning("⚠️ Using sample data (error loading default)")
        
        return pipeline.clean_data(df)

    # Main content based on selected page
    if page == "🏠 Home":
        home_page()
    elif page == "🤖 ML Predictions":
        ml_predictions_page(load_lottery_data(uploaded_file, use_sample_data), ml_confidence_threshold)
    elif page == "⚛️ Quantum Demo":
        quantum_demo_page(quantum_shots)
    elif page == "📊 Data Analysis":
        data_analysis_page(load_lottery_data(uploaded_file, use_sample_data))
    elif page == "ℹ️ About":
        about_page()
    
    # Footer
    st.markdown("---")
    st.markdown(
        '<div style="text-align: center; padding: 20px; color: #666;">'
        '<p>Made by: <strong>Taahirah Denmark</strong></p>'
        '</div>',
        unsafe_allow_html=True
    )

def home_page():
    """Home page with overview and quick actions"""
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🤖 Machine Learning Approach
        Our RandomForest model analyzes historical lottery patterns to predict future numbers:
        
        - **Feature Engineering**: Creates patterns from previous draws
        - **Multi-Model Architecture**: Separate models for each number position
        - **Statistical Features**: Includes frequency analysis and trends
        - **Confidence Scoring**: Provides accuracy estimates
        """)
        
        if st.button("🚀 Try ML Predictions", type="primary"):
            st.session_state.navigate_to = "🤖 ML Predictions"
            st.rerun()
    
    with col2:
        st.markdown("""
        ### ⚛️ Quantum Computing Demo
        Experience Grover's Algorithm for quantum search in lottery number selection:
        
        - **Grover's Algorithm**: Quantum search with quadratic speedup
        - **Superposition**: Explores all possibilities simultaneously  
        - **Quantum Advantage**: Faster than classical random search
        - **Visual Results**: Interactive probability distributions
        """)
        
        if st.button("🔮 Try Quantum Demo", type="primary"):
            st.session_state.navigate_to = "⚛️ Quantum Demo"
            st.rerun()
    
    # Quick stats
    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🎯 ML Models", "6", "Main + Powerball")
    with col2:
        st.metric("⚛️ Qubits Used", "4-6", "For demo efficiency")
    with col3:
        st.metric("📊 Features", "100+", "Statistical patterns")
    with col4:
        st.metric("🔄 Quantum Iterations", "~3", "Optimal for search")

def ml_predictions_page(df, confidence_threshold):
    """Machine Learning predictions page"""
    st.markdown("## 🤖 Machine Learning Predictions")
    
    if df is None or len(df) < 10:
        st.error("❌ Insufficient data for ML training. Please upload more lottery data.")
        return
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.markdown("### ⚙️ ML Configuration")
        
        lookback_periods = st.slider("Lookback Periods", 3, 10, 5)
        n_estimators = st.slider("Random Forest Trees", 50, 200, 100)
        
        train_model = st.button("🏋️ Train & Predict", type="primary")
        
        # Quick prediction with default settings
        quick_predict = st.button("⚡ Quick Prediction", help="Use pre-configured settings")
    
    with col1:
        if train_model or quick_predict:
            with st.spinner("🔄 Training ML model..."):
                # Data pipeline
                pipeline = LotteryDataPipeline()
                features, targets = pipeline.create_features(df, lookback_periods)
                
                if features is None or len(features) < 5:
                    st.error("❌ Not enough data to create training features")
                    return
                
                # Train model
                predictor = LotteryPredictor()
                metrics = predictor.train(features, targets)
                
                # Get latest prediction
                latest_features = pipeline.get_latest_features(df, lookback_periods)
                if latest_features is not None:
                    prediction = predictor.predict_next_draw(latest_features)
                    
                    # Display prediction
                    display_ml_prediction(prediction, metrics, confidence_threshold)
                else:
                    st.error("❌ Could not generate features for prediction")
        
        else:
            st.info("👆 Click 'Train & Predict' to generate ML-based lottery predictions")
            
            # Show sample prediction
            st.markdown("### 🎲 Sample Prediction")
            sample_pred = generate_random_prediction()
            display_prediction_numbers(
                sample_pred['predicted_numbers']['main'],
                sample_pred['predicted_numbers']['powerball'],
                sample_pred['confidence_scores']['main_avg'],
                "Sample (Random)"
            )

def display_ml_prediction(prediction, metrics, confidence_threshold):
    """Display ML prediction results"""
    st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
    st.markdown("### 🎯 ML Prediction Results")
    
    main_numbers = prediction['predicted_numbers']['main']
    powerball = prediction['predicted_numbers']['powerball']
    main_confidence = prediction['confidence_scores']['main_avg']
    pb_confidence = prediction['confidence_scores']['powerball']
    
    # Display numbers
    display_prediction_numbers(main_numbers, powerball, main_confidence, "ML Model")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Model performance metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("🎯 Main Numbers Accuracy", f"{metrics['main_numbers_avg_accuracy']:.1%}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("🔴 Powerball Accuracy", f"{metrics['powerball_accuracy']:.1%}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("📊 Overall Score", f"{metrics['overall_avg_accuracy']:.1%}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Confidence analysis
    st.markdown("### 📈 Confidence Analysis")
    
    confidence_data = {
        'Position': [f'Num {i+1}' for i in range(5)] + ['Powerball'],
        'Confidence': prediction['confidence_scores']['main_individual'] + [pb_confidence],
        'Number': main_numbers + [powerball]
    }
    
    fig = px.bar(
        pd.DataFrame(confidence_data),
        x='Position', y='Confidence',
        color='Confidence',
        color_continuous_scale='RdYlGn',
        title="Prediction Confidence by Position",
        text='Number'
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

def display_prediction_numbers(main_numbers, powerball, confidence, source):
    """Display lottery numbers in a visually appealing format"""
    st.markdown(f"**{source} Prediction** (Confidence: {confidence:.1%})")
    
    # Create HTML for number balls
    numbers_html = "**Main Numbers:** "
    for num in main_numbers:
        numbers_html += f'<span class="number-ball">{num:02d}</span>'
    
    numbers_html += " **Powerball:** "
    numbers_html += f'<span class="number-ball powerball">{powerball:02d}</span>'
    
    st.markdown(numbers_html, unsafe_allow_html=True)

def quantum_demo_page(quantum_shots):
    """Quantum computing demonstration page"""
    st.markdown("## ⚛️ Quantum Computing Demo")
    
    st.markdown("""
    Experience **Grover's Algorithm** - a quantum search algorithm that can find marked items 
    in an unsorted database quadratically faster than classical algorithms!
    """)
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.markdown("### ⚙️ Quantum Settings")
        
        search_space_size = st.selectbox(
            "Search Space Size",
            [16, 32, 64],
            index=1,
            help="Must be power of 2. Larger spaces are more impressive but slower."
        )
        
        num_marked = st.slider(
            "Number of 'Lucky' Items",
            1, min(8, search_space_size//4), 
            2,
            help="How many numbers we're searching for"
        )
        
        run_grover = st.button("🚀 Run Grover's Algorithm", type="primary")
        run_lottery_quantum = st.button("🎰 Quantum Lottery Selection")
    
    with col1:
        if run_grover:
            with st.spinner("⚛️ Running quantum circuit..."):
                demo = QuantumLotteryDemo()
                
                # Generate random marked items
                marked_items = np.random.choice(
                    range(search_space_size), 
                    size=num_marked, 
                    replace=False
                ).tolist()
                
                results = demo.grovers_algorithm(
                    search_space_size, 
                    marked_items, 
                    shots=quantum_shots
                )
                
                display_quantum_results(demo, results)
        
        elif run_lottery_quantum:
            with st.spinner("🔮 Quantum lottery number selection..."):
                demo = QuantumLotteryDemo()
                lottery_results = demo.simulate_lottery_selection("powerball")
                
                display_quantum_lottery(lottery_results)
        
        else:
            st.info("👆 Click a button above to run quantum demonstrations")
            
            # Show explanation
            st.markdown("""
            ### 🧠 How It Works
            
            1. **Superposition**: Quantum computer explores all possibilities simultaneously
            2. **Oracle**: Marks the target items we're searching for  
            3. **Amplitude Amplification**: Increases probability of finding marked items
            4. **Measurement**: Collapses to most likely outcomes
            
            **Quantum Advantage**: Classical search needs O(N) steps on average, 
            Grover's algorithm needs only O(√N) steps!
            """)

def display_quantum_results(demo, results):
    """Display quantum algorithm results"""
    st.markdown('<div class="quantum-box">', unsafe_allow_html=True)
    st.markdown("### 🎯 Quantum Search Results")
    
    analysis = results['analysis']
    circuit_info = results['circuit_info']
    
    # Key metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("🎯 Success Rate", f"{analysis['success_probability']:.1%}")
    with col2:
        st.metric("⚡ Quantum Advantage", f"{analysis['quantum_advantage']:.1f}x")
    with col3:
        classical_prob = len(circuit_info['marked_items']) / circuit_info['search_space_size']
        st.metric("📊 vs Random", f"{classical_prob:.1%}")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Visualization
    fig = create_quantum_visualization(results)
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed results
    with st.expander("🔬 Detailed Quantum Analysis"):
        st.markdown(demo.get_demo_summary())

def display_quantum_lottery(lottery_results):
    """Display quantum lottery selection results"""
    st.markdown('<div class="quantum-box">', unsafe_allow_html=True)
    st.markdown("### 🎰 Quantum-Selected Numbers")
    
    main_numbers = lottery_results['selected_numbers']['main']
    powerball = lottery_results['selected_numbers']['powerball']
    
    display_prediction_numbers(main_numbers, powerball, 0.75, "Quantum Algorithm")
    
    st.markdown("### ⚛️ Quantum Details")
    st.write(f"**Powerball Quantum Advantage:** {lottery_results['quantum_details']['powerball_quantum_advantage']:.1f}x better than random")
    
    st.markdown('</div>', unsafe_allow_html=True)

def create_quantum_visualization(results):
    """Create interactive visualization of quantum results"""
    counts = results['counts']
    analysis = results['analysis']
    circuit_info = results['circuit_info']
    
    # Prepare data
    states = list(counts.keys())
    counts_values = list(counts.values())
    probabilities = [c/sum(counts_values) for c in counts_values]
    
    # Convert binary to decimal
    decimal_states = [int(state, 2) for state in states]
    
    # Create colors (highlight marked items)
    colors = ['red' if decimal in circuit_info['marked_items'] else 'blue' 
              for decimal in decimal_states]
    
    # Sort by probability for better visualization
    sorted_data = sorted(zip(decimal_states, probabilities, colors), 
                        key=lambda x: x[1], reverse=True)
    decimal_states, probabilities, colors = zip(*sorted_data)
    
    # Take top 10 for visualization
    if len(decimal_states) > 10:
        decimal_states = decimal_states[:10]
        probabilities = probabilities[:10]
        colors = colors[:10]
    
    # Create subplot
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Quantum State Probabilities', 'Classical vs Quantum Success'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Plot 1: Quantum results
    fig.add_trace(
        go.Bar(
            x=decimal_states,
            y=probabilities,
            marker_color=colors,
            name="Quantum States",
            text=[f"{p:.1%}" for p in probabilities],
            textposition="outside"
        ),
        row=1, col=1
    )
    
    # Plot 2: Comparison
    classical_prob = len(circuit_info['marked_items']) / circuit_info['search_space_size']
    quantum_prob = analysis['success_probability']
    
    fig.add_trace(
        go.Bar(
            x=['Classical (Random)', 'Quantum (Grover)'],
            y=[classical_prob, quantum_prob],
            marker_color=['gray', 'blue'],
            name="Success Probability",
            text=[f"{classical_prob:.1%}", f"{quantum_prob:.1%}"],
            textposition="outside"
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        title="Quantum Search Demonstration",
        showlegend=False,
        height=400
    )
    
    fig.update_xaxes(title_text="Quantum State (Decimal)", row=1, col=1)
    fig.update_yaxes(title_text="Probability", row=1, col=1)
    fig.update_xaxes(title_text="Method", row=1, col=2)
    fig.update_yaxes(title_text="Success Probability", row=1, col=2)
    
    return fig

def data_analysis_page(df):
    """Data analysis and visualization page"""
    st.markdown("## 📊 Data Analysis")
    
    if df is None or len(df) == 0:
        st.error("❌ No data available for analysis")
        return
    
    # Basic statistics
    st.markdown("### 📈 Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📅 Total Draws", len(df))
    with col2:
        date_range = (df['Date'].max() - df['Date'].min()).days if 'Date' in df.columns else 0
        st.metric("📆 Date Range", f"{date_range} days")
    with col3:
        st.metric("🔢 Columns", len(df.columns))
    with col4:
        st.metric("✅ Completeness", f"{(1-df.isnull().sum().sum()/(len(df)*len(df.columns))):.1%}")
    
    # Number frequency analysis
    st.markdown("### 🎯 Number Frequency Analysis")
    
    number_cols = ['Num1', 'Num2', 'Num3', 'Num4', 'Num5']
    if all(col in df.columns for col in number_cols):
        
        # Main numbers frequency
        all_numbers = df[number_cols].values.flatten()
        frequency_data = pd.Series(all_numbers).value_counts().sort_index()
        
        fig = px.bar(
            x=frequency_data.index,
            y=frequency_data.values,
            title="Main Numbers Frequency Distribution",
            labels={'x': 'Number', 'y': 'Frequency'}
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Powerball frequency
        if 'Powerball' in df.columns:
            pb_freq = df['Powerball'].value_counts().sort_index()
            
            fig2 = px.bar(
                x=pb_freq.index,
                y=pb_freq.values,
                title="Powerball Frequency Distribution",
                labels={'x': 'Powerball Number', 'y': 'Frequency'},
                color=pb_freq.values,
                color_continuous_scale='Reds'
            )
            st.plotly_chart(fig2, use_container_width=True)
    
    # Time series analysis
    if 'Date' in df.columns:
        st.markdown("### 📅 Time Series Analysis")
        
        # Average numbers over time
        df_copy = df.copy()
        if all(col in df.columns for col in number_cols):
            df_copy['avg_main_number'] = df_copy[number_cols].mean(axis=1)
            
            fig3 = px.line(
                df_copy,
                x='Date',
                y='avg_main_number',
                title="Average Main Number Over Time"
            )
            st.plotly_chart(fig3, use_container_width=True)
    
    # Raw data display
    with st.expander("📋 Raw Data"):
        st.dataframe(df, use_container_width=True)

def about_page():
    """About page with project information"""
    st.markdown("## ℹ️ About Quantum Lottery Predictor")
    
    st.markdown("""
    ### 🎯 Project Overview
    
    This project demonstrates the intersection of **Machine Learning** and **Quantum Computing** 
    in the context of lottery number prediction. While lottery numbers are fundamentally random,
    this application showcases advanced computational techniques in an engaging way.
    
    ### 🧠 Technologies Used
    
    #### Machine Learning Stack
    - **Scikit-learn**: RandomForest models for pattern recognition
    - **Pandas & NumPy**: Data processing and numerical computing  
    - **Feature Engineering**: Statistical patterns from historical draws
    
    #### Quantum Computing Stack
    - **Qiskit**: IBM's quantum computing framework
    - **Grover's Algorithm**: Quantum search with quadratic speedup
    - **Quantum Simulation**: Classical simulation of quantum circuits
    
    #### Web Application Stack
    - **Streamlit**: Interactive web application framework
    - **Plotly**: Interactive visualizations and charts
    - **Custom CSS**: Enhanced user interface design
    
    ### 🔬 Educational Value
    
    This project serves as an educational demonstration of:
    
    1. **Machine Learning Concepts**
       - Feature engineering from time series data
       - Multi-output classification problems
       - Model evaluation and confidence scoring
    
    2. **Quantum Computing Principles**
       - Superposition and quantum parallelism
       - Quantum search algorithms
       - Measurement and probability distributions
    
    3. **Software Engineering Practices**
       - Modular code architecture
       - Interactive web application development
       - Data pipeline design
    
    ### ⚠️ Important Disclaimer
    
    **This is a demonstration project for educational purposes only.** 
    
    - Lottery numbers are **truly random** and cannot be predicted
    - Past results do **not** influence future draws
    - This tool is for **learning** quantum computing and ML concepts
    - **Do not use for actual gambling decisions**
    
    ### 🚀 Future Enhancements
    
    Potential improvements and extensions:
    - Real-time data integration
    - More sophisticated quantum algorithms  
    - Additional ML models (Neural Networks, XGBoost)
    - Multi-lottery support
    - Advanced visualizations
    
    ### 👨‍💻 Technical Implementation
    
    The project architecture follows these principles:
    - **Separation of Concerns**: Data, ML, and Quantum modules are independent
    - **Extensibility**: Easy to add new algorithms or data sources
    - **User Experience**: Intuitive interface with real-time feedback
    - **Performance**: Optimized for interactive use
    """)
    
    # Technical specs
    with st.expander("🔧 Technical Specifications"):
        st.code("""
        Data Pipeline:
        - Feature extraction from historical lottery draws
        - Statistical pattern recognition
        - Time series preprocessing
        
        ML Model:
        - RandomForest with 100 trees per position
        - Separate models for each number position
        - Cross-validation for model assessment
        
        Quantum Demo:
        - 4-6 qubit Grover's algorithm
        - Optimal iteration calculation
        - Classical simulation backend
        """, language="yaml")

if __name__ == "__main__":
    main()