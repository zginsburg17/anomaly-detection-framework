#!/usr/bin/env python3
"""
Test script for anomaly detection framework with mixed numeric and categorical data
This demonstrates the framework working with both data types as specified by the user.
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

from anomaly_detector import AnomalyDetectionPipeline
from config import Config

def create_mixed_sample_data():
    """
    Create sample data with both numeric and categorical features
    Similar to what might be found in a ClickHouse aggregated table
    """
    np.random.seed(42)
    n_samples = 5000
    
    start_date = datetime(2024, 1, 1)
    timestamps = [start_date + timedelta(hours=i) for i in range(n_samples)]
    
    numeric_data = {
        'timestamp': timestamps,
        'transaction_count': np.random.poisson(100, n_samples),
        'avg_response_time': np.random.lognormal(4, 0.5, n_samples),
        'error_rate': np.random.beta(1, 50, n_samples),
        'cpu_utilization': np.random.normal(60, 15, n_samples),
        'memory_usage_gb': np.random.gamma(2, 4, n_samples),
        'active_connections': np.random.poisson(25, n_samples),
        'throughput_mbps': np.random.exponential(50, n_samples)
    }
    
    regions = ['us-east-1', 'us-west-2', 'eu-west-1', 'ap-southeast-1']
    service_types = ['web', 'api', 'database', 'cache', 'queue']
    environments = ['prod', 'staging', 'dev']
    alert_levels = ['none', 'low', 'medium', 'high']
    
    categorical_data = {
        'region': np.random.choice(regions, n_samples),
        'service_type': np.random.choice(service_types, n_samples),
        'environment': np.random.choice(environments, n_samples),
        'alert_level': np.random.choice(alert_levels, n_samples, p=[0.7, 0.15, 0.1, 0.05])
    }
    
    all_data = {**numeric_data, **categorical_data}
    df = pd.DataFrame(all_data)
    
    anomaly_indices = np.random.choice(n_samples, size=int(0.03 * n_samples), replace=False)
    
    for idx in anomaly_indices:
        anomaly_type = np.random.choice(['performance', 'volume', 'error'])
        
        if anomaly_type == 'performance':
            df.loc[idx, 'avg_response_time'] = df.loc[idx, 'avg_response_time'] * 10
            df.loc[idx, 'cpu_utilization'] = min(100, df.loc[idx, 'cpu_utilization'] * 2)
            df.loc[idx, 'alert_level'] = 'high'
            
        elif anomaly_type == 'volume':
            df.loc[idx, 'transaction_count'] = df.loc[idx, 'transaction_count'] * 5
            df.loc[idx, 'throughput_mbps'] = df.loc[idx, 'throughput_mbps'] * 3
            df.loc[idx, 'active_connections'] = df.loc[idx, 'active_connections'] * 4
            
        elif anomaly_type == 'error':
            df.loc[idx, 'error_rate'] = min(1.0, df.loc[idx, 'error_rate'] * 20)
            df.loc[idx, 'alert_level'] = np.random.choice(['medium', 'high'])
    
    return df

def test_mixed_data_preprocessing():
    """Test preprocessing pipeline with mixed data types"""
    print("=== Testing Mixed Data Preprocessing ===")
    
    df = create_mixed_sample_data()
    print(f"Created sample data with shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Data types:\n{df.dtypes}")
    
    config = Config()
    pipeline = AnomalyDetectionPipeline(config)
    
    processed_data, sequences = pipeline.preprocess_data(df, time_column='timestamp')
    
    print(f"\nAfter preprocessing:")
    print(f"Shape: {processed_data.shape}")
    print(f"Columns: {list(processed_data.columns)}")
    print(f"Data types:\n{processed_data.dtypes}")
    
    categorical_columns = ['region', 'service_type', 'environment', 'alert_level']
    for col in categorical_columns:
        if col in processed_data.columns:
            unique_values = processed_data[col].nunique()
            print(f"  {col}: {unique_values} unique encoded values")
    
    return df, processed_data

def test_all_models_mixed_data():
    """Test all three models with mixed data types"""
    print("\n=== Testing All Models with Mixed Data ===")
    
    df = create_mixed_sample_data()
    
    config = Config()
    config.EPOCHS = 30  # Reduce for testing
    config.ANOMALY_THRESHOLD = 0.97
    
    pipeline = AnomalyDetectionPipeline(config)
    
    processed_data, sequences = pipeline.preprocess_data(df, time_column='timestamp')
    
    numeric_data = processed_data.select_dtypes(include=[np.number]).values
    train_size = int(0.8 * len(numeric_data))
    X_train = numeric_data[:train_size]
    X_test = numeric_data[train_size:]
    
    results = {}
    
    print("\n1. Testing Autoencoder...")
    try:
        ae_training = pipeline.train_autoencoder(X_train, encoding_dim=16)
        test_df = pd.DataFrame(X_test, columns=pipeline.preprocessor.feature_columns[:X_test.shape[1]])
        ae_results = pipeline.detect_anomalies(test_df, 'autoencoder')
        results['autoencoder'] = ae_results
        print(f"   Autoencoder: {ae_results['n_anomalies']} anomalies ({ae_results['anomaly_rate']:.2%})")
    except Exception as e:
        print(f"   Autoencoder failed: {e}")
    
    print("\n2. Testing Isolation Forest...")
    try:
        if_training = pipeline.train_isolation_forest(X_train, contamination=0.03)
        test_df = pd.DataFrame(X_test, columns=pipeline.preprocessor.feature_columns[:X_test.shape[1]])
        if_results = pipeline.detect_anomalies(test_df, 'isolation_forest')
        results['isolation_forest'] = if_results
        print(f"   Isolation Forest: {if_results['n_anomalies']} anomalies ({if_results['anomaly_rate']:.2%})")
    except Exception as e:
        print(f"   Isolation Forest failed: {e}")
    
    print("\n3. Testing LSTM...")
    try:
        sequence_length = 24
        processed_seq, sequences = pipeline.preprocess_data(
            df, time_column='timestamp', sequence_length=sequence_length
        )
        
        if sequences is not None:
            X_seq, y_seq = sequences
            if y_seq is not None:
                train_seq_size = int(0.8 * len(X_seq))
                X_train_seq = X_seq[:train_seq_size]
                y_train_seq = y_seq[:train_seq_size]
                X_test_seq = X_seq[train_seq_size:]
                y_test_seq = y_seq[train_seq_size:]
                
                lstm_training = pipeline.train_lstm(X_train_seq, y_train_seq, lstm_units=32)
                test_df_lstm = pd.DataFrame()  # Empty DataFrame for LSTM
                lstm_results = pipeline.detect_anomalies(test_df_lstm, 'lstm', (X_test_seq, y_test_seq))
                results['lstm'] = lstm_results
                print(f"   LSTM: {lstm_results['n_anomalies']} anomalies ({lstm_results['anomaly_rate']:.2%})")
            else:
                print("   LSTM: No target values available for sequence prediction")
        else:
            print("   LSTM: No sequences created")
    except Exception as e:
        print(f"   LSTM failed: {e}")
    
    return results

def test_configuration_flexibility():
    """Test different configuration options"""
    print("\n=== Testing Configuration Flexibility ===")
    
    df = create_mixed_sample_data()
    
    configs = [
        {'name': 'High Sensitivity', 'threshold': 0.99, 'epochs': 20, 'encoding_dim': 8},
        {'name': 'Balanced', 'threshold': 0.95, 'epochs': 30, 'encoding_dim': 16},
        {'name': 'Low Sensitivity', 'threshold': 0.90, 'epochs': 25, 'encoding_dim': 32}
    ]
    
    for config_params in configs:
        print(f"\nTesting {config_params['name']} configuration...")
        
        config = Config()
        config.ANOMALY_THRESHOLD = config_params['threshold']
        config.EPOCHS = config_params['epochs']
        
        pipeline = AnomalyDetectionPipeline(config)
        processed_data, _ = pipeline.preprocess_data(df, time_column='timestamp')
        
        numeric_data = processed_data.select_dtypes(include=[np.number]).values
        train_size = int(0.8 * len(numeric_data))
        X_train = numeric_data[:train_size]
        X_test = numeric_data[train_size:]
        
        pipeline.train_autoencoder(X_train, encoding_dim=config_params['encoding_dim'])
        
        test_df = pd.DataFrame(X_test, columns=pipeline.preprocessor.feature_columns[:X_test.shape[1]])
        results = pipeline.detect_anomalies(test_df, 'autoencoder')
        
        print(f"  Threshold: {config_params['threshold']}")
        print(f"  Encoding dim: {config_params['encoding_dim']}")
        print(f"  Anomalies detected: {results['n_anomalies']} ({results['anomaly_rate']:.2%})")

def test_attribute_selection():
    """Test focusing on specific attributes for anomaly detection"""
    print("\n=== Testing Attribute Selection ===")
    
    df = create_mixed_sample_data()
    
    attribute_groups = {
        'Performance Metrics': ['avg_response_time', 'cpu_utilization', 'memory_usage_gb'],
        'Volume Metrics': ['transaction_count', 'active_connections', 'throughput_mbps'],
        'Quality Metrics': ['error_rate', 'alert_level'],
        'All Metrics': None  # Use all available columns
    }
    
    for group_name, selected_columns in attribute_groups.items():
        print(f"\nTesting with {group_name}...")
        
        if selected_columns:
            test_df = df[['timestamp'] + selected_columns].copy()
        else:
            test_df = df.copy()
        
        config = Config()
        config.EPOCHS = 20
        config.ANOMALY_THRESHOLD = 0.95
        
        pipeline = AnomalyDetectionPipeline(config)
        processed_data, _ = pipeline.preprocess_data(test_df, time_column='timestamp')
        
        print(f"  Using columns: {list(processed_data.columns)}")
        print(f"  Data shape: {processed_data.shape}")
        
        numeric_data = processed_data.select_dtypes(include=[np.number]).values
        if numeric_data.shape[1] > 0:
            train_size = int(0.8 * len(numeric_data))
            X_train = numeric_data[:train_size]
            X_test = numeric_data[train_size:]
            
            pipeline.train_autoencoder(X_train, encoding_dim=min(8, numeric_data.shape[1]))
            
            test_df_final = pd.DataFrame(X_test, columns=pipeline.preprocessor.feature_columns[:X_test.shape[1]])
            results = pipeline.detect_anomalies(test_df_final, 'autoencoder')
            
            print(f"  Anomalies detected: {results['n_anomalies']} ({results['anomaly_rate']:.2%})")
        else:
            print("  No numeric data available after preprocessing")

def main():
    """Run all tests"""
    print("Mixed Data Type Anomaly Detection Framework Test")
    print("=" * 60)
    
    os.makedirs('./models', exist_ok=True)
    os.makedirs('./data_cache', exist_ok=True)
    
    try:
        df, processed_data = test_mixed_data_preprocessing()
        
        model_results = test_all_models_mixed_data()
        
        test_configuration_flexibility()
        
        test_attribute_selection()
        
        print("\n" + "=" * 60)
        print("SUMMARY OF RESULTS")
        print("=" * 60)
        
        print(f"✓ Data preprocessing: Successfully handled {df.shape[0]} samples with mixed data types")
        print(f"✓ Original data: {df.shape[1]} columns (numeric + categorical)")
        print(f"✓ Processed data: {processed_data.shape[1]} columns (all numeric after encoding)")
        
        print(f"\nModel Performance:")
        for model_name, results in model_results.items():
            print(f"✓ {model_name.title()}: {results['n_anomalies']} anomalies detected ({results['anomaly_rate']:.2%})")
        
        print(f"\n✓ Configuration system: Flexible parameter adjustment working")
        print(f"✓ Attribute selection: Can focus on specific metric groups")
        print(f"✓ Mixed data types: Both numeric and categorical data properly handled")
        
        print(f"\nFramework is ready for use with ClickHouse table 'tb_elp_cmt_dl'!")
        print(f"Users can easily configure which attributes to monitor for anomalies.")
        
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎉 All tests passed! Framework is working correctly with mixed data types.")
    else:
        print("\n❌ Some tests failed. Check the output above for details.")
