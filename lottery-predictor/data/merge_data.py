"""
Script to merge and standardize lottery data from multiple sources
"""

import pandas as pd
from datetime import datetime
import numpy as np

def parse_texas_data():
    """Parse Texas lottery CSV format"""
    df = pd.read_csv('texas_powerball.csv', header=None)
    
    # Texas format: Game,Month,Day,Year,Num1,Num2,Num3,Num4,Num5,Powerball,PowerPlay
    df.columns = ['Game', 'Month', 'Day', 'Year', 'Num1', 'Num2', 'Num3', 'Num4', 'Num5', 'Powerball', 'PowerPlay']
    
    # Create proper date format
    df['Date'] = pd.to_datetime(df[['Year', 'Month', 'Day']])
    
    # Select relevant columns and sort by date
    df = df[['Date', 'Num1', 'Num2', 'Num3', 'Num4', 'Num5', 'Powerball', 'PowerPlay']].sort_values('Date')
    
    return df

def parse_existing_data():
    """Parse existing powerball_results.csv"""
    df = pd.read_csv('powerball_results.csv')
    
    # Convert date string to datetime
    df['Date'] = pd.to_datetime(df['Date'])
    
    return df

def merge_datasets():
    """Merge all datasets and remove duplicates"""
    
    # Load datasets
    texas_df = parse_texas_data()
    existing_df = parse_existing_data()
    
    print(f"Texas data: {len(texas_df)} records from {texas_df['Date'].min()} to {texas_df['Date'].max()}")
    print(f"Existing data: {len(existing_df)} records from {existing_df['Date'].min()} to {existing_df['Date'].max()}")
    
    # Combine datasets
    combined_df = pd.concat([texas_df, existing_df], ignore_index=True)
    
    # Remove duplicates based on date (keep first occurrence)
    combined_df = combined_df.drop_duplicates(subset=['Date'], keep='first')
    
    # Sort by date (newest first for better training)
    combined_df = combined_df.sort_values('Date', ascending=False).reset_index(drop=True)
    
    # Ensure all columns are proper data types
    number_cols = ['Num1', 'Num2', 'Num3', 'Num4', 'Num5', 'Powerball', 'PowerPlay']
    for col in number_cols:
        combined_df[col] = pd.to_numeric(combined_df[col], errors='coerce')
    
    # Remove any rows with missing values
    combined_df = combined_df.dropna()
    
    print(f"\nMerged dataset: {len(combined_df)} unique records")
    print(f"Date range: {combined_df['Date'].min()} to {combined_df['Date'].max()}")
    
    # Save merged dataset
    combined_df.to_csv('powerball_merged.csv', index=False)
    print("Saved merged dataset as 'powerball_merged.csv'")
    
    return combined_df

if __name__ == "__main__":
    merged_data = merge_datasets()
    
    # Show basic statistics
    print("\nDataset Statistics:")
    print(f"Total draws: {len(merged_data)}")
    print(f"Date range: {merged_data['Date'].min().strftime('%Y-%m-%d')} to {merged_data['Date'].max().strftime('%Y-%m-%d')}")
    
    # Show number frequency
    print("\nMain Number Ranges:")
    for i in range(1, 6):
        col = f'Num{i}'
        print(f"  {col}: {merged_data[col].min()}-{merged_data[col].max()}")
    
    print(f"Powerball: {merged_data['Powerball'].min()}-{merged_data['Powerball'].max()}")
    print(f"PowerPlay: {merged_data['PowerPlay'].min()}-{merged_data['PowerPlay'].max()}")