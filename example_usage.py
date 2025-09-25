#!/usr/bin/env python3
"""
Example usage of the Anomaly Detection Framework
This file shows how to use the framework with your own data and configuration.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

from anomaly_detector import AnomalyDetectionPipeline
from config import Config

def example_with_csv_data():
    """
    Example: Using the framework with CSV data instead of ClickHouse
    """
    print("=== Example: CSV Data Anomaly Detection ===")
    
    np.random.seed(42)
    dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='H')
    
    normal_data = {
        'timestamp': dates,
        'cpu_usage': np.random.normal(50, 10, len(dates)) + 20 * np.sin(np.arange(len(dates)) * 2 * np.pi / 24),
        'memory_usage': np.random.normal(60, 15, len(dates)),
        'network_io': np.random.exponential(100, len(dates)),
        'disk_io': np.random.gamma(2, 50, len(dates)),
        'response_time': np.random.lognormal(2, 0.5, len(dates))
    }
    
    anomaly_indices = np.random.choice(len(dates), size=int(0.05 * len(dates)), replace=False)
    for idx in anomaly_indices:
        normal_data['cpu_usage'][idx] *= 3  # CPU spikes
        normal_data['response_time'][idx] *= 5  # Response time spikes
    
    df = pd.DataFrame(normal_data)
    
    csv_path = './data_cache/sample_data.csv'
    os.makedirs('./data_cache', exist_ok=True)
    df.to_csv(csv_path, index=False)
    
    config = Config()
    config.EPOCHS = 50  # Reduce for demo
    config.ANOMALY_THRESHOLD = 0.95
    
    pipeline = AnomalyDetectionPipeline(config)
    
    processed_data, _ = pipeline.preprocess_data(df, time_column='timestamp')
    
    numeric_data = processed_data.select_dtypes(include=[np.number]).values
    train_size = int(0.8 * len(numeric_data))
    X_train = numeric_data[:train_size]
    X_test = numeric_data[train_size:]
    
    print("Training Autoencoder...")
    pipeline.train_autoencoder(X_train, encoding_dim=16)
    
    print("Training Isolation Forest...")
    pipeline.train_isolation_forest(X_train, contamination=0.05)
    
    test_df = pd.DataFrame(X_test, columns=pipeline.preprocessor.feature_columns[:X_test.shape[1]])
    
    print("Detecting anomalies with Autoencoder...")
    ae_results = pipeline.detect_anomalies(test_df, 'autoencoder')
    
    print("Detecting anomalies with Isolation Forest...")
    if_results = pipeline.detect_anomalies(test_df, 'isolation_forest')
    
    print(f"\nAutoencoder detected {ae_results['n_anomalies']} anomalies ({ae_results['anomaly_rate']:.2%})")
    print(f"Isolation Forest detected {if_results['n_anomalies']} anomalies ({if_results['anomaly_rate']:.2%})")
    
    ae_report = pipeline.create_anomaly_report(test_df, ae_results)
    print(f"Autoencoder report saved to: {ae_report}")
    
    return pipeline, ae_results, if_results


def example_with_clickhouse_template():
    """
    Template for using the framework with ClickHouse data
    Fill in your connection details and table information
    """
    print("=== Example: ClickHouse Template ===")
    
    
    config = Config()
    pipeline = AnomalyDetectionPipeline(config)
    
    print("Exploring data structure...")
    try:
        exploration = pipeline.connect_and_explore_data('tb_elp_cmt_dl')
        print("Available tables:", exploration['tables'])
        if exploration['schema'] is not None:
            print("Table schema:")
            print(exploration['schema'])
    except Exception as e:
        print(f"Connection failed (expected without credentials): {e}")
        print("Fill in your ClickHouse credentials in .env file to use this example")
        return None
    
    
    
    
    
    
    
    print("Template ready - fill in your specific configuration!")
    return pipeline


def example_custom_attributes():
    """
    Example: Focusing on specific attributes for anomaly detection
    """
    print("=== Example: Custom Attributes Focus ===")
    
    np.random.seed(42)
    n_samples = 10000
    
    attributes_data = {
        'transaction_amount': np.random.lognormal(3, 1, n_samples),
        'transaction_frequency': np.random.poisson(5, n_samples),
        'user_session_duration': np.random.gamma(2, 30, n_samples),
        'api_response_time': np.random.exponential(200, n_samples),
        'error_rate': np.random.beta(1, 20, n_samples),
        'concurrent_users': np.random.normal(100, 25, n_samples),
        'database_connections': np.random.poisson(10, n_samples),
        'cache_hit_rate': np.random.beta(8, 2, n_samples)
    }
    
    anomaly_indices = np.random.choice(n_samples, size=int(0.03 * n_samples), replace=False)
    for idx in anomaly_indices:
        attributes_data['transaction_amount'][idx] *= 10  # Unusually large transactions
        attributes_data['api_response_time'][idx] *= 20   # Slow responses
        attributes_data['error_rate'][idx] = min(1.0, attributes_data['error_rate'][idx] * 50)  # High error rates
    
    df = pd.DataFrame(attributes_data)
    
    config = Config()
    config.ANOMALY_THRESHOLD = 0.98  # More sensitive detection
    config.EPOCHS = 100
    
    pipeline = AnomalyDetectionPipeline(config)
    
    processed_data, _ = pipeline.preprocess_data(df)
    
    print("Attributes being monitored:")
    for col in df.columns:
        print(f"  - {col}: mean={df[col].mean():.2f}, std={df[col].std():.2f}")
    
    numeric_data = processed_data.values
    train_size = int(0.8 * len(numeric_data))
    X_train = numeric_data[:train_size]
    X_test = numeric_data[train_size:]
    
    print("\nTraining models...")
    pipeline.train_autoencoder(X_train, encoding_dim=8)  # Smaller encoding for focused attributes
    pipeline.train_isolation_forest(X_train, contamination=0.03)
    
    test_df = pd.DataFrame(X_test, columns=processed_data.columns)
    
    ae_results = pipeline.detect_anomalies(test_df, 'autoencoder')
    if_results = pipeline.detect_anomalies(test_df, 'isolation_forest')
    
    print(f"\nResults for custom attributes:")
    print(f"Autoencoder: {ae_results['n_anomalies']} anomalies ({ae_results['anomaly_rate']:.2%})")
    print(f"Isolation Forest: {if_results['n_anomalies']} anomalies ({if_results['anomaly_rate']:.2%})")
    
    anomalous_samples = test_df[ae_results['anomalies'] == 1]
    normal_samples = test_df[ae_results['anomalies'] == 0]
    
    print(f"\nAttribute analysis for detected anomalies:")
    for col in df.columns:
        if col in test_df.columns:
            normal_mean = normal_samples[col].mean() if len(normal_samples) > 0 else 0
            anomaly_mean = anomalous_samples[col].mean() if len(anomalous_samples) > 0 else 0
            print(f"  {col}: Normal={normal_mean:.3f}, Anomalous={anomaly_mean:.3f}")
    
    return pipeline, ae_results, if_results


if __name__ == "__main__":
    print("Anomaly Detection Framework Examples")
    print("=" * 50)
    
    print("\n1. CSV Data Example:")
    try:
        example_with_csv_data()
    except Exception as e:
        print(f"CSV example failed: {e}")
    
    print("\n2. ClickHouse Template:")
    try:
        example_with_clickhouse_template()
    except Exception as e:
        print(f"ClickHouse template failed: {e}")
    
    print("\n3. Custom Attributes Example:")
    try:
        example_custom_attributes()
    except Exception as e:
        print(f"Custom attributes example failed: {e}")
    
    print("\nAll examples completed!")
