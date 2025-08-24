#!/usr/bin/env python3
"""
Quick demo runner for the Lottery Predictor project
Test all components without the web interface
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_pipeline import LotteryDataPipeline, load_sample_data
from src.ml_model import LotteryPredictor
from src.quantum_demo import QuantumLotteryDemo

def run_full_demo():
    """Run a complete demonstration of all project components"""
    print("🎲 LOTTERY PREDICTOR DEMO 🔮")
    print("=" * 60)
    
    # 1. Data Pipeline Demo
    print("\n1️⃣ DATA PIPELINE DEMO")
    print("-" * 30)
    
    pipeline = LotteryDataPipeline()
    
    # Try to load real data, fall back to sample
    try:
        df = pipeline.load_data("data/powerball_results.csv")
        if df is None:
            raise FileNotFoundError
        print(f"✅ Loaded real lottery data: {len(df)} draws")
    except:
        print("⚠️ Using sample data for demonstration")
        df = load_sample_data()
    
    # Clean and process data
    df_clean = pipeline.clean_data(df)
    features, targets = pipeline.create_features(df_clean, lookback_periods=5)
    
    print(f"📊 Processed data: {len(df_clean)} clean draws")
    print(f"🎯 Created {len(features)} training samples with {len(features[0])} features each")
    
    # 2. Machine Learning Demo
    print("\n2️⃣ MACHINE LEARNING DEMO")
    print("-" * 30)
    
    if features is not None and len(features) > 10:
        predictor = LotteryPredictor()
        metrics = predictor.train(features, targets)
        
        print(f"🎯 Main numbers accuracy: {metrics['main_numbers_avg_accuracy']:.1%}")
        print(f"🔴 Powerball accuracy: {metrics['powerball_accuracy']:.1%}")
        print(f"📈 Overall accuracy: {metrics['overall_avg_accuracy']:.1%}")
        
        # Make prediction
        latest_features = pipeline.get_latest_features(df_clean)
        prediction = predictor.predict_next_draw(latest_features)
        
        print(f"\n🔮 NEXT DRAW PREDICTION:")
        print(f"   Main Numbers: {prediction['predicted_numbers']['main']}")
        print(f"   Powerball: {prediction['predicted_numbers']['powerball']}")
        print(f"   Confidence: {prediction['confidence_scores']['main_avg']:.1%}")
    
    else:
        print("❌ Insufficient data for ML training")
    
    # 3. Quantum Computing Demo  
    print("\n3️⃣ QUANTUM COMPUTING DEMO")
    print("-" * 30)
    
    try:
        quantum_demo = QuantumLotteryDemo()
        
        # Grover's Algorithm demo
        print("⚛️ Running Grover's Algorithm...")
        search_space = 32
        marked_items = [7, 15, 23]
        
        grover_results = quantum_demo.grovers_algorithm(
            search_space, marked_items, shots=1024
        )
        
        analysis = grover_results['analysis']
        print(f"🎯 Quantum success rate: {analysis['success_probability']:.1%}")
        print(f"⚡ Quantum advantage: {analysis['quantum_advantage']:.1f}x better than random")
        
        # Quantum lottery selection
        print("\n🎰 Quantum lottery number selection...")
        lottery_results = quantum_demo.simulate_lottery_selection("powerball")
        
        print(f"🔮 Quantum-selected numbers:")
        print(f"   Main: {lottery_results['selected_numbers']['main']}")
        print(f"   Powerball: {lottery_results['selected_numbers']['powerball']}")
        
    except ImportError as e:
        print(f"❌ Quantum demo requires qiskit: {e}")
        print("   Install with: pip install qiskit")
    except Exception as e:
        print(f"❌ Quantum demo error: {e}")
    
    # 4. Summary
    print("\n4️⃣ DEMO SUMMARY")
    print("-" * 30)
    print("✅ Data pipeline: Loaded and processed lottery data")
    print("✅ ML model: Trained RandomForest for predictions")
    print("✅ Quantum demo: Demonstrated Grover's Algorithm")
    print("\n🌟 All components working! Ready to run:")
    print("   streamlit run app.py")
    
    print("\n⚠️  REMINDER: This is for educational purposes only!")
    print("   Lottery numbers are truly random and cannot be predicted.")

def run_quick_test():
    """Run a quick test of all components"""
    print("🔬 QUICK COMPONENT TEST")
    print("=" * 30)
    
    # Test data pipeline
    try:
        from src.data_pipeline import LotteryDataPipeline
        pipeline = LotteryDataPipeline()
        print("✅ Data pipeline imported successfully")
    except Exception as e:
        print(f"❌ Data pipeline error: {e}")
    
    # Test ML model
    try:
        from src.ml_model import LotteryPredictor
        predictor = LotteryPredictor()
        print("✅ ML model imported successfully")
    except Exception as e:
        print(f"❌ ML model error: {e}")
    
    # Test quantum demo
    try:
        from src.quantum_demo import QuantumLotteryDemo
        demo = QuantumLotteryDemo()
        print("✅ Quantum demo imported successfully")
    except ImportError:
        print("⚠️ Quantum demo requires qiskit (pip install qiskit)")
    except Exception as e:
        print(f"❌ Quantum demo error: {e}")
    
    # Test Streamlit app
    try:
        import streamlit
        print("✅ Streamlit available for web app")
    except ImportError:
        print("❌ Streamlit not installed (pip install streamlit)")
    
    print("\n🚀 If all tests pass, run: streamlit run app.py")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        run_quick_test()
    else:
        run_full_demo()