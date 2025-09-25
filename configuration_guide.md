# Configuration Guide for Anomaly Detection Framework

This guide helps you configure the anomaly detection framework for your specific use case with ClickHouse data.

## Quick Start Configuration

### 1. Database Connection Setup

Copy the example environment file and fill in your details:
```bash
cp .env.example .env
```

Edit `.env` with your ClickHouse connection details:
```env
CLICKHOUSE_HOST=your_clickhouse_host
CLICKHOUSE_PORT=9000
CLICKHOUSE_USER=your_username
CLICKHOUSE_PASSWORD=your_password
CLICKHOUSE_DATABASE=dcw_glrs_clean

# Model configuration
ANOMALY_THRESHOLD=0.95
BATCH_SIZE=32
EPOCHS=100
LEARNING_RATE=0.001
```

### 2. Explore Your Data Structure

Before configuring anomaly detection, understand your data:

```python
from anomaly_detector import AnomalyDetectionPipeline

pipeline = AnomalyDetectionPipeline()

# Explore the table structure
exploration = pipeline.connect_and_explore_data('tb_elp_cmt_dl')
print("Available tables:", exploration['tables'])
print("Schema:", exploration['schema'])
print("Sample data:", exploration['sample_data'].head())
```

## Configuration Options

### Model Parameters

#### Autoencoder Configuration
```python
config = Config()
config.LEARNING_RATE = 0.001      # Learning rate for training
config.EPOCHS = 100               # Number of training epochs
config.BATCH_SIZE = 32            # Batch size for training
config.ANOMALY_THRESHOLD = 0.95   # Percentile threshold (95th percentile)

# Train with custom parameters
pipeline.train_autoencoder(
    X_train,
    encoding_dim=32,              # Size of the encoded representation
    epochs=150,                   # Override config epochs
    batch_size=64                 # Override config batch size
)
```

#### LSTM Configuration (for time series)
```python
pipeline.train_lstm(
    X_train, y_train,
    lstm_units=50,                # Number of LSTM units
    epochs=100,
    batch_size=32
)
```

#### Isolation Forest Configuration
```python
pipeline.train_isolation_forest(
    X_train,
    contamination=0.1             # Expected proportion of anomalies
)
```

### Data Preprocessing Configuration

#### Time-based Features
```python
# If your data has timestamps
processed_data, sequences = pipeline.preprocess_data(
    data,
    time_column='your_timestamp_column',
    sequence_length=24            # For LSTM, length of sequences
)
```

#### Custom Feature Engineering
```python
# Focus on specific columns
target_columns = ['metric1', 'metric2', 'metric3']
processed_data, _ = pipeline.preprocess_data(
    data,
    target_columns=target_columns
)
```

## Use Case Specific Configurations

### 1. System Performance Monitoring

For monitoring system metrics (CPU, memory, network):

```python
config = Config()
config.ANOMALY_THRESHOLD = 0.98   # High sensitivity
config.EPOCHS = 200               # More training for complex patterns

# Focus on performance metrics
performance_columns = [
    'cpu_usage', 'memory_usage', 'disk_io', 
    'network_io', 'response_time'
]

# Use autoencoder for complex patterns
pipeline.train_autoencoder(X_train, encoding_dim=16)
```

### 2. Business Transaction Monitoring

For monitoring business metrics and transactions:

```python
config = Config()
config.ANOMALY_THRESHOLD = 0.95   # Moderate sensitivity
config.BATCH_SIZE = 64            # Larger batches for transaction data

# Focus on business metrics
business_columns = [
    'transaction_amount', 'transaction_count', 
    'user_activity', 'conversion_rate'
]

# Use isolation forest for interpretable results
pipeline.train_isolation_forest(X_train, contamination=0.05)
```

### 3. Time Series Anomaly Detection

For sequential data with temporal patterns:

```python
config = Config()
config.EPOCHS = 150
config.LEARNING_RATE = 0.0005     # Lower learning rate for stability

# Prepare sequences
processed_data, sequences = pipeline.preprocess_data(
    data,
    time_column='timestamp',
    sequence_length=48            # 48 time steps (e.g., hours)
)

# Use LSTM for temporal patterns
if sequences:
    X_seq, y_seq = sequences
    pipeline.train_lstm(X_seq, y_seq, lstm_units=100)
```

## Advanced Configuration

### Custom Preprocessing Pipeline

```python
from data_preprocessor import DataPreprocessor

# Create custom preprocessor
preprocessor = DataPreprocessor()

# Custom preprocessing steps
df_processed = preprocessor.handle_missing_values(df, strategy='median')
df_processed = preprocessor.create_rolling_features(
    df_processed, 
    columns=['metric1', 'metric2'], 
    windows=[3, 7, 14]
)
df_processed = preprocessor.scale_features(df_processed, method='minmax')
```

### Model Ensemble

```python
# Train multiple models
pipeline.train_autoencoder(X_train, encoding_dim=32)
pipeline.train_isolation_forest(X_train, contamination=0.05)

# Compare results
ae_results = pipeline.detect_anomalies(test_data, 'autoencoder')
if_results = pipeline.detect_anomalies(test_data, 'isolation_forest')

# Combine predictions (ensemble)
combined_anomalies = (ae_results['anomalies'] + if_results['anomalies']) >= 1
```

### Custom Thresholds

```python
# Set different thresholds for different models
autoencoder = pipeline.models['autoencoder']
autoencoder.threshold_percentile = 99  # More sensitive

isolation_forest = pipeline.models['isolation_forest']
isolation_forest.contamination = 0.02  # Expect 2% anomalies
```

## Data-Specific Configurations

### For Aggregated Data (like your ClickHouse table)

```python
# Configuration for pre-aggregated metrics
config = Config()
config.ANOMALY_THRESHOLD = 0.95
config.EPOCHS = 100

# Load aggregated data
data = pipeline.load_data(
    'tb_elp_cmt_dl',
    additional_filters="WHERE aggregation_period = 'hourly'",
    limit=50000  # Start with a manageable sample
)

# Preprocessing for aggregated data
processed_data, _ = pipeline.preprocess_data(
    data,
    time_column='aggregation_timestamp'  # Your timestamp column
)
```

### Handling High-Dimensional Data

```python
# For data with many features
config = Config()
config.BATCH_SIZE = 128           # Larger batches
config.LEARNING_RATE = 0.0001     # Lower learning rate

# Use larger encoding dimension
pipeline.train_autoencoder(
    X_train, 
    encoding_dim=64,              # Larger encoding for complex data
    epochs=200
)
```

## Performance Tuning

### Memory Optimization
```python
# For large datasets
config = Config()
config.BATCH_SIZE = 16            # Smaller batches
config.DATA_CACHE_PATH = '/tmp/anomaly_cache'  # Use faster storage

# Process data in chunks
chunk_size = 10000
for i in range(0, len(data), chunk_size):
    chunk = data[i:i+chunk_size]
    # Process chunk
```

### Speed Optimization
```python
# For faster training
config = Config()
config.EPOCHS = 50                # Fewer epochs
config.BATCH_SIZE = 128           # Larger batches

# Use simpler models
pipeline.train_isolation_forest(X_train)  # Faster than neural networks
```

## Monitoring and Alerting Configuration

### Real-time Detection
```python
# Configuration for real-time anomaly detection
def detect_realtime_anomalies(new_data):
    processed_new_data, _ = pipeline.preprocess_data(new_data)
    results = pipeline.detect_anomalies(processed_new_data, 'autoencoder')
    
    # Alert if anomalies detected
    if results['n_anomalies'] > 0:
        print(f"ALERT: {results['n_anomalies']} anomalies detected!")
        return results['anomalies']
    
    return None
```

### Batch Processing
```python
# Configuration for batch processing
def process_daily_batch():
    yesterday = datetime.now() - timedelta(days=1)
    start_time = yesterday.strftime('%Y-%m-%d 00:00:00')
    end_time = yesterday.strftime('%Y-%m-%d 23:59:59')
    
    data = pipeline.load_data(
        'tb_elp_cmt_dl',
        time_column='timestamp',
        start_time=start_time,
        end_time=end_time
    )
    
    # Process and detect anomalies
    processed_data, _ = pipeline.preprocess_data(data)
    results = pipeline.detect_anomalies(processed_data, 'autoencoder')
    
    # Generate report
    report_path = pipeline.create_anomaly_report(processed_data, results)
    return report_path
```

## Troubleshooting Configuration

### Common Issues and Solutions

1. **High False Positive Rate**
   ```python
   config.ANOMALY_THRESHOLD = 0.99  # Increase threshold
   # or
   pipeline.train_isolation_forest(X_train, contamination=0.01)  # Lower contamination
   ```

2. **Missing Anomalies**
   ```python
   config.ANOMALY_THRESHOLD = 0.90  # Decrease threshold
   # or
   pipeline.train_isolation_forest(X_train, contamination=0.10)  # Higher contamination
   ```

3. **Poor Model Performance**
   ```python
   config.EPOCHS = 300              # More training
   config.LEARNING_RATE = 0.0001    # Lower learning rate
   # or try different model
   pipeline.train_isolation_forest(X_train)  # Sometimes simpler is better
   ```

4. **Memory Issues**
   ```python
   config.BATCH_SIZE = 16           # Smaller batches
   # Process data in chunks
   ```

## Validation and Testing

### Model Validation
```python
# Split data for validation
train_size = int(0.6 * len(data))
val_size = int(0.2 * len(data))

X_train = data[:train_size]
X_val = data[train_size:train_size+val_size]
X_test = data[train_size+val_size:]

# Train with validation
pipeline.train_autoencoder(X_train, X_val)

# Test performance
results = pipeline.detect_anomalies(X_test, 'autoencoder')
```

### A/B Testing Different Configurations
```python
# Test different configurations
configs = [
    {'threshold': 0.95, 'encoding_dim': 16},
    {'threshold': 0.98, 'encoding_dim': 32},
    {'threshold': 0.99, 'encoding_dim': 64}
]

for config_params in configs:
    # Train model with config
    # Evaluate performance
    # Compare results
    pass
```

This configuration guide should help you customize the framework for your specific anomaly detection needs with the ClickHouse data.
</example>
