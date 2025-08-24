"""
Data Pipeline for Lottery Number Processing
Handles loading, cleaning, and feature engineering for lottery prediction
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List
import os

class LotteryDataPipeline:
    """
    Pipeline for processing lottery data and creating features for ML models
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.features = None
        self.targets = None
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        """Load lottery data from CSV file"""
        try:
            df = pd.read_csv(file_path)
            print(f"Loaded {len(df)} lottery draws from {file_path}")
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate lottery data"""
        if df is None:
            return None
            
        # Remove any rows with missing values
        df = df.dropna()
        
        # Convert date column
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
            df = df.dropna(subset=['Date'])
            df = df.sort_values('Date')
        
        # Convert number columns to integers
        number_columns = ['Num1', 'Num2', 'Num3', 'Num4', 'Num5', 'Powerball']
        for col in number_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Remove any rows where number conversion failed
        df = df.dropna(subset=number_columns)
        
        print(f"After cleaning: {len(df)} valid draws")
        return df
    
    def create_features(self, df: pd.DataFrame, lookback_periods: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create features from historical draws to predict next draw
        
        Args:
            df: Clean lottery dataframe
            lookback_periods: Number of previous draws to use as features
            
        Returns:
            features: Array of feature vectors
            targets: Array of target values (next draw numbers)
        """
        if df is None or len(df) < lookback_periods + 1:
            return None, None
        
        # Extract number columns
        number_columns = ['Num1', 'Num2', 'Num3', 'Num4', 'Num5', 'Powerball']
        numbers_df = df[number_columns].copy()
        
        features = []
        targets = []
        
        # Create sliding window features
        for i in range(lookback_periods, len(numbers_df)):
            # Features: previous 'lookback_periods' draws flattened
            feature_window = []
            
            for j in range(i - lookback_periods, i):
                feature_window.extend(numbers_df.iloc[j].values)
            
            # Add statistical features from recent draws
            recent_draws = numbers_df.iloc[i - lookback_periods:i]
            
            # Mean of each position
            feature_window.extend(recent_draws.mean().values)
            
            # Standard deviation of each position
            feature_window.extend(recent_draws.std().fillna(0).values)
            
            # Most common numbers in recent draws
            all_recent_numbers = recent_draws[['Num1', 'Num2', 'Num3', 'Num4', 'Num5']].values.flatten()
            unique_numbers, counts = np.unique(all_recent_numbers, return_counts=True)
            
            # Frequency features for numbers 1-69 (main balls)
            frequency_features = np.zeros(69)
            for num, count in zip(unique_numbers, counts):
                if 1 <= num <= 69:
                    frequency_features[int(num-1)] = count
            
            feature_window.extend(frequency_features)
            
            # Powerball frequency (1-39, updated for current rules)
            recent_powerballs = recent_draws['Powerball'].values
            pb_frequency = np.zeros(39)
            for pb in recent_powerballs:
                if 1 <= pb <= 39:
                    pb_frequency[int(pb-1)] += 1
            
            feature_window.extend(pb_frequency)
            
            # Additional advanced features with larger dataset
            # Time-based features (day of week, month, season)
            if 'Date' in df.columns and i < len(df):
                draw_date = df.iloc[i]['Date']
                if pd.notna(draw_date):
                    feature_window.extend([
                        draw_date.weekday(),  # Day of week (0-6)
                        draw_date.month,      # Month (1-12) 
                        (draw_date.month % 12) // 3,  # Season (0-3)
                        draw_date.day,        # Day of month
                    ])
                else:
                    feature_window.extend([0, 1, 0, 1])  # Default values
            else:
                feature_window.extend([0, 1, 0, 1])  # Default values
            
            # Gap analysis - days since number last appeared (for main numbers only)
            main_numbers_recent = recent_draws[['Num1', 'Num2', 'Num3', 'Num4', 'Num5']].values.flatten()
            gap_features = []
            for num in range(1, 70):  # Numbers 1-69
                # Find most recent occurrence
                days_since = lookback_periods + 1  # Default to max if not found
                for j, draw_nums in enumerate(main_numbers_recent):
                    if num == draw_nums:
                        days_since = j + 1
                        break
                gap_features.append(min(days_since, lookback_periods))  # Cap at lookback period
            feature_window.extend(gap_features[:20])  # Use only first 20 to keep manageable
            
            # Sum and product features for patterns
            recent_sums = [sum(row[:5]) for _, row in recent_draws.iterrows()]
            feature_window.extend([
                np.mean(recent_sums),      # Average sum
                np.std(recent_sums),       # Sum variance
                max(recent_sums),          # Max sum in period
                min(recent_sums),          # Min sum in period
            ])
            
            features.append(feature_window)
            
            # Target: next draw numbers
            targets.append(numbers_df.iloc[i].values)
        
        self.features = np.array(features)
        self.targets = np.array(targets)
        
        print(f"Created {len(features)} feature samples with {len(features[0])} features each")
        return self.features, self.targets
    
    def scale_features(self, X_train: np.ndarray, X_test: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """Scale features using StandardScaler"""
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled, None
    
    def get_latest_features(self, df: pd.DataFrame, lookback_periods: int = 10) -> np.ndarray:
        """Get features for the most recent draws to predict next draw"""
        if df is None or len(df) < lookback_periods:
            return None
        
        number_columns = ['Num1', 'Num2', 'Num3', 'Num4', 'Num5', 'Powerball']
        numbers_df = df[number_columns].copy()
        
        # Use the last 'lookback_periods' draws
        recent_draws = numbers_df.tail(lookback_periods)
        
        # Create feature vector matching training features
        feature_window = []
        
        # Flatten recent draws
        for _, row in recent_draws.iterrows():
            feature_window.extend(row.values)
        
        # Statistical features
        feature_window.extend(recent_draws.mean().values)
        feature_window.extend(recent_draws.std().fillna(0).values)
        
        # Frequency features for main numbers (1-69)
        all_recent_numbers = recent_draws[['Num1', 'Num2', 'Num3', 'Num4', 'Num5']].values.flatten()
        unique_numbers, counts = np.unique(all_recent_numbers, return_counts=True)
        
        frequency_features = np.zeros(69)
        for num, count in zip(unique_numbers, counts):
            if 1 <= num <= 69:
                frequency_features[int(num-1)] = count
        
        feature_window.extend(frequency_features)
        
        # Powerball frequency (1-39, updated for current rules)
        recent_powerballs = recent_draws['Powerball'].values
        pb_frequency = np.zeros(39)
        for pb in recent_powerballs:
            if 1 <= pb <= 39:
                pb_frequency[int(pb-1)] += 1
        
        feature_window.extend(pb_frequency)
        
        # Time-based features (use most recent draw date)
        if 'Date' in df.columns:
            latest_date = df.iloc[-1]['Date']
            if pd.notna(latest_date):
                feature_window.extend([
                    latest_date.weekday(),  # Day of week (0-6)
                    latest_date.month,      # Month (1-12) 
                    (latest_date.month % 12) // 3,  # Season (0-3)
                    latest_date.day,        # Day of month
                ])
            else:
                feature_window.extend([0, 1, 0, 1])  # Default values
        else:
            feature_window.extend([0, 1, 0, 1])  # Default values
        
        # Gap analysis - days since number last appeared
        main_numbers_recent = recent_draws[['Num1', 'Num2', 'Num3', 'Num4', 'Num5']].values.flatten()
        gap_features = []
        for num in range(1, 70):  # Numbers 1-69
            days_since = lookback_periods + 1  # Default to max if not found
            for j, draw_nums in enumerate(main_numbers_recent):
                if num == draw_nums:
                    days_since = j + 1
                    break
            gap_features.append(min(days_since, lookback_periods))
        feature_window.extend(gap_features[:20])  # Use only first 20
        
        # Sum and product features for patterns
        recent_sums = [sum(row[:5]) for _, row in recent_draws.iterrows()]
        feature_window.extend([
            np.mean(recent_sums),      # Average sum
            np.std(recent_sums),       # Sum variance
            max(recent_sums),          # Max sum in period
            min(recent_sums),          # Min sum in period
        ])
        
        return np.array([feature_window])

def load_sample_data():
    """Load sample lottery data for testing"""
    sample_data = {
        'Date': pd.date_range('2024-01-01', periods=100, freq='3D'),
        'Num1': np.random.randint(1, 70, 100),
        'Num2': np.random.randint(1, 70, 100),
        'Num3': np.random.randint(1, 70, 100),
        'Num4': np.random.randint(1, 70, 100),
        'Num5': np.random.randint(1, 70, 100),
        'Powerball': np.random.randint(1, 27, 100),
        'PowerPlay': ['2x'] * 50 + ['3x'] * 30 + ['4x'] * 20
    }
    
    df = pd.DataFrame(sample_data)
    
    # Ensure no duplicate numbers in each row
    for i in range(len(df)):
        numbers = [df.iloc[i]['Num1'], df.iloc[i]['Num2'], df.iloc[i]['Num3'], 
                  df.iloc[i]['Num4'], df.iloc[i]['Num5']]
        
        # Make numbers unique by adjusting duplicates
        seen = set()
        for j, num in enumerate(numbers):
            while num in seen:
                num = np.random.randint(1, 70)
            seen.add(num)
            df.iloc[i, j + 1] = num  # +1 because Date is first column
    
    return df

if __name__ == "__main__":
    # Test the pipeline
    pipeline = LotteryDataPipeline()
    
    # Try to load real data first
    data_path = "../data/powerball_results.csv"
    if os.path.exists(data_path):
        df = pipeline.load_data(data_path)
    else:
        print("Using sample data for testing")
        df = load_sample_data()
    
    df_clean = pipeline.clean_data(df)
    features, targets = pipeline.create_features(df_clean)
    
    if features is not None:
        print(f"Features shape: {features.shape}")
        print(f"Targets shape: {targets.shape}")
        
        # Get latest features for prediction
        latest_features = pipeline.get_latest_features(df_clean)
        print(f"Latest features shape: {latest_features.shape}")