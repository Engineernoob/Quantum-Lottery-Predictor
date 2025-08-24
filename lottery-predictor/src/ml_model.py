"""
Machine Learning Model for Lottery Number Prediction
Uses RandomForest to predict lottery numbers based on historical patterns
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, mean_squared_error
from sklearn.multioutput import MultiOutputClassifier
import pickle
import os
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')

class LotteryPredictor:
    """
    Machine Learning model for predicting lottery numbers using Random Forest
    """
    
    def __init__(self):
        self.main_number_models = {}  # Separate model for each main number position
        self.powerball_model = None
        self.is_trained = False
        self.feature_importance = None
        self.training_history = {}
        
    def prepare_targets(self, targets: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Separate targets into main numbers and powerball
        
        Args:
            targets: Array of shape (n_samples, 6) where last column is powerball
            
        Returns:
            Dictionary with separated targets
        """
        return {
            'main_numbers': targets[:, :5].astype(int),  # First 5 columns
            'powerball': targets[:, 5].astype(int)       # Last column
        }
    
    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Train Random Forest models for lottery prediction
        
        Args:
            X: Features array
            y: Targets array (6 columns: 5 main numbers + powerball)
            
        Returns:
            Dictionary with training metrics
        """
        print("Training lottery prediction models...")
        
        # Prepare targets
        targets = self.prepare_targets(y)
        main_numbers = targets['main_numbers']
        powerball = targets['powerball']
        
        # Split data
        X_train, X_test, y_main_train, y_main_test = train_test_split(
            X, main_numbers, test_size=0.2, random_state=42
        )
        _, _, y_pb_train, y_pb_test = train_test_split(
            X, powerball, test_size=0.2, random_state=42
        )
        
        metrics = {}
        
        # Train separate models for each main number position
        print("Training main number models...")
        main_accuracies = []
        
        for i in range(5):
            print(f"  Training model for position {i+1}...")
            
            # Create classifier for this position with enhanced parameters
            model = RandomForestClassifier(
                n_estimators=200,        # More trees for better performance
                max_depth=15,            # Deeper trees for complex patterns
                min_samples_split=10,    # Require more samples to split
                min_samples_leaf=5,      # Require more samples per leaf
                max_features='sqrt',     # Use sqrt of features for better generalization
                random_state=42 + i,
                n_jobs=-1,
                class_weight='balanced'  # Handle class imbalance
            )
            
            # Train on this position's numbers
            y_pos_train = y_main_train[:, i]
            y_pos_test = y_main_test[:, i]
            
            model.fit(X_train, y_pos_train)
            self.main_number_models[f'pos_{i+1}'] = model
            
            # Calculate accuracy for this position
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_pos_test, y_pred)
            main_accuracies.append(accuracy)
            
            print(f"    Position {i+1} accuracy: {accuracy:.4f}")
        
        metrics['main_numbers_avg_accuracy'] = np.mean(main_accuracies)
        metrics['main_numbers_accuracies'] = main_accuracies
        
        # Train Powerball model
        print("Training Powerball model...")
        self.powerball_model = RandomForestClassifier(
            n_estimators=200,        # More trees for better performance
            max_depth=12,            # Deeper trees for complex patterns
            min_samples_split=8,     # Require more samples to split
            min_samples_leaf=4,      # Require more samples per leaf
            max_features='sqrt',     # Use sqrt of features for better generalization
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'  # Handle class imbalance
        )
        
        self.powerball_model.fit(X_train, y_pb_train)
        
        # Calculate Powerball accuracy
        y_pb_pred = self.powerball_model.predict(X_test)
        pb_accuracy = accuracy_score(y_pb_test, y_pb_pred)
        metrics['powerball_accuracy'] = pb_accuracy
        
        print(f"Powerball accuracy: {pb_accuracy:.4f}")
        
        # Overall metrics
        metrics['overall_avg_accuracy'] = (metrics['main_numbers_avg_accuracy'] + pb_accuracy) / 2
        
        # Feature importance (use first main number model as representative)
        self.feature_importance = self.main_number_models['pos_1'].feature_importances_
        
        # Cross-validation scores (with error handling for rare classes)
        try:
            cv_scores = cross_val_score(
                self.main_number_models['pos_1'], X, main_numbers[:, 0], cv=3
            )
            metrics['cv_score_mean'] = cv_scores.mean()
            metrics['cv_score_std'] = cv_scores.std()
        except ValueError as e:
            print(f"Cross-validation failed due to rare classes: {e}")
            metrics['cv_score_mean'] = 0.0
            metrics['cv_score_std'] = 0.0
        
        self.is_trained = True
        self.training_history = metrics
        
        print(f"\nTraining completed!")
        print(f"Average main numbers accuracy: {metrics['main_numbers_avg_accuracy']:.4f}")
        print(f"Powerball accuracy: {pb_accuracy:.4f}")
        print(f"Overall average accuracy: {metrics['overall_avg_accuracy']:.4f}")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Predict lottery numbers
        
        Args:
            X: Features for prediction
            
        Returns:
            Dictionary with predictions and probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Predict main numbers
        main_predictions = []
        main_probabilities = []
        
        for i in range(5):
            model = self.main_number_models[f'pos_{i+1}']
            pred = model.predict(X)
            proba = model.predict_proba(X)
            
            main_predictions.append(pred)
            main_probabilities.append(proba)
        
        main_predictions = np.array(main_predictions).T
        
        # Predict Powerball
        pb_prediction = self.powerball_model.predict(X)
        pb_probabilities = self.powerball_model.predict_proba(X)
        
        # Ensure no duplicate numbers in main predictions
        cleaned_predictions = []
        for i in range(len(main_predictions)):
            numbers = main_predictions[i].tolist()
            
            # Remove duplicates by replacing with alternative predictions
            seen = set()
            cleaned = []
            
            for j, num in enumerate(numbers):
                if num in seen:
                    # Find alternative from probability distribution
                    model = self.main_number_models[f'pos_{j+1}']
                    proba = model.predict_proba(X[i:i+1])[0]
                    
                    # Get top alternatives not already used
                    sorted_indices = np.argsort(proba)[::-1]
                    for idx in sorted_indices:
                        alternative = model.classes_[idx]
                        if alternative not in seen:
                            num = alternative
                            break
                
                seen.add(num)
                cleaned.append(num)
            
            cleaned_predictions.append(cleaned)
        
        return {
            'main_numbers': np.array(cleaned_predictions),
            'powerball': pb_prediction,
            'main_probabilities': main_probabilities,
            'powerball_probabilities': pb_probabilities
        }
    
    def predict_next_draw(self, X: np.ndarray) -> Dict[str, any]:
        """
        Predict the next lottery draw with confidence scores
        
        Args:
            X: Features for the latest data
            
        Returns:
            Formatted prediction results
        """
        predictions = self.predict(X)
        
        main_numbers = predictions['main_numbers'][0]  # First (and likely only) prediction
        powerball = predictions['powerball'][0]
        
        # Calculate confidence scores
        main_confidences = []
        for i in range(5):
            proba = predictions['main_probabilities'][i][0]  # First sample
            max_confidence = np.max(proba)
            main_confidences.append(max_confidence)
        
        pb_proba = predictions['powerball_probabilities'][0]
        pb_confidence = np.max(pb_proba)
        
        # Sort main numbers (traditional lottery format)
        sorted_main = sorted(main_numbers.tolist())
        
        return {
            'predicted_numbers': {
                'main': sorted_main,
                'powerball': int(powerball)
            },
            'confidence_scores': {
                'main_avg': np.mean(main_confidences),
                'main_individual': main_confidences,
                'powerball': pb_confidence
            },
            'raw_predictions': {
                'main': main_numbers.tolist(),
                'powerball': int(powerball)
            }
        }
    
    def get_feature_importance(self, top_n: int = 10) -> Dict[str, float]:
        """Get the most important features"""
        if self.feature_importance is None:
            return {}
        
        # Get top features
        top_indices = np.argsort(self.feature_importance)[-top_n:][::-1]
        top_features = {}
        
        for i, idx in enumerate(top_indices):
            top_features[f'feature_{idx}'] = self.feature_importance[idx]
        
        return top_features
    
    def save_model(self, filepath: str):
        """Save trained model to file"""
        if not self.is_trained:
            print("Warning: Saving untrained model")
        
        model_data = {
            'main_number_models': self.main_number_models,
            'powerball_model': self.powerball_model,
            'is_trained': self.is_trained,
            'feature_importance': self.feature_importance,
            'training_history': self.training_history
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model from file"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.main_number_models = model_data['main_number_models']
        self.powerball_model = model_data['powerball_model']
        self.is_trained = model_data['is_trained']
        self.feature_importance = model_data.get('feature_importance')
        self.training_history = model_data.get('training_history', {})
        
        print(f"Model loaded from {filepath}")

def generate_random_prediction() -> Dict[str, any]:
    """Generate a random prediction for comparison"""
    main_numbers = sorted(np.random.choice(range(1, 70), 5, replace=False))
    powerball = np.random.randint(1, 27)
    
    return {
        'predicted_numbers': {
            'main': main_numbers,
            'powerball': int(powerball)
        },
        'confidence_scores': {
            'main_avg': 0.05,  # Random baseline
            'main_individual': [0.05] * 5,
            'powerball': 0.04
        },
        'raw_predictions': {
            'main': main_numbers,
            'powerball': int(powerball)
        }
    }

if __name__ == "__main__":
    # Test the ML model
    from data_pipeline import LotteryDataPipeline
    
    print("Testing Lottery Prediction Model...")
    
    # Load and prepare data
    pipeline = LotteryDataPipeline()
    
    try:
        df = pipeline.load_data("../data/powerball_results.csv")
        if df is None:
            raise FileNotFoundError
    except:
        print("Using sample data for testing")
        from data_pipeline import load_sample_data
        df = load_sample_data()
    
    df_clean = pipeline.clean_data(df)
    features, targets = pipeline.create_features(df_clean)
    
    if features is not None and len(features) > 10:
        # Train model
        predictor = LotteryPredictor()
        metrics = predictor.train(features, targets)
        
        # Make prediction
        latest_features = pipeline.get_latest_features(df_clean)
        if latest_features is not None:
            prediction = predictor.predict_next_draw(latest_features)
            
            print(f"\n{'='*50}")
            print("NEXT DRAW PREDICTION")
            print(f"{'='*50}")
            print(f"Main Numbers: {prediction['predicted_numbers']['main']}")
            print(f"Powerball: {prediction['predicted_numbers']['powerball']}")
            print(f"Average Confidence: {prediction['confidence_scores']['main_avg']:.4f}")
            print(f"Powerball Confidence: {prediction['confidence_scores']['powerball']:.4f}")
        
        # Feature importance
        importance = predictor.get_feature_importance()
        print(f"\nTop Feature Importances:")
        for feature, score in importance.items():
            print(f"  {feature}: {score:.4f}")
    
    else:
        print("Insufficient data for training model")