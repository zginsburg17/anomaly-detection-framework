# Anomaly Detection ML Solution

A comprehensive machine learning solution for anomaly detection using ClickHouse data and TensorFlow.

## Features

- **Multiple ML Models**: Autoencoder, LSTM, and Isolation Forest for different types of anomaly detection
- **ClickHouse Integration**: Direct connection and querying of ClickHouse databases
- **Data Preprocessing**: Automated data cleaning, feature engineering, and scaling
- **Time Series Support**: Built-in support for time-based anomaly detection
- **Comprehensive Evaluation**: Model performance metrics and comparison
- **Visualization**: Training history plots and anomaly reports
- **Configurable Pipeline**: Flexible configuration for different use cases

## Installation

1. Clone or download this project
2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Copy the environment configuration:
```bash
cp .env.example .env
```

4. Edit `.env` file with your ClickHouse connection details:
```
CLICKHOUSE_HOST=your_clickhouse_host
CLICKHOUSE_PORT=9000
CLICKHOUSE_USER=your_username
CLICKHOUSE_PASSWORD=your_password
CLICKHOUSE_DATABASE=your_database
```

## Quick Start

### 1. Explore Your Data
```bash
python main.py --table your_table_name --explore-only
```

### 2. Run Anomaly Detection
```bash
python main.py --table your_table_name --models autoencoder isolation_forest
```

### 3. Time Series Anomaly Detection
```bash
python main.py --table your_table_name --time-column timestamp --models lstm autoencoder --sequence-length 20
```

## Usage Examples

### Basic Anomaly Detection
```python
from anomaly_detector import AnomalyDetectionPipeline

pipeline = AnomalyDetectionPipeline()

# Run full pipeline
results = pipeline.run_full_pipeline(
    table_name='your_table',
    model_types=['autoencoder', 'isolation_forest']
)
```

### Custom Configuration
```python
from config import Config
from anomaly_detector import AnomalyDetectionPipeline

config = Config()
config.ANOMALY_THRESHOLD = 0.99  # 99th percentile
config.EPOCHS = 200
config.BATCH_SIZE = 64

pipeline = AnomalyDetectionPipeline(config)
```

### Manual Step-by-Step Process
```python
pipeline = AnomalyDetectionPipeline()

# 1. Explore data
exploration = pipeline.connect_and_explore_data('your_table')

# 2. Load and preprocess data
data = pipeline.load_data('your_table')
processed_data, sequences = pipeline.preprocess_data(data)

# 3. Train models
numeric_data = processed_data.select_dtypes(include=[np.number]).values
pipeline.train_autoencoder(numeric_data)
pipeline.train_isolation_forest(numeric_data)

# 4. Detect anomalies
anomalies = pipeline.detect_anomalies(processed_data, 'autoencoder')
```

## Models

### 1. Autoencoder
- **Best for**: High-dimensional data, complex patterns
- **Type**: Unsupervised neural network
- **Output**: Reconstruction error-based anomaly scores

### 2. LSTM (Long Short-Term Memory)
- **Best for**: Time series data, sequential patterns
- **Type**: Supervised/unsupervised recurrent neural network
- **Output**: Prediction error-based anomaly scores

### 3. Isolation Forest
- **Best for**: Fast detection, interpretable results
- **Type**: Unsupervised tree-based ensemble
- **Output**: Isolation-based anomaly scores

## Configuration

Key configuration parameters in `config.py`:

- `ANOMALY_THRESHOLD`: Percentile threshold for anomaly detection (default: 0.95)
- `BATCH_SIZE`: Training batch size (default: 32)
- `EPOCHS`: Number of training epochs (default: 100)
- `LEARNING_RATE`: Learning rate for neural networks (default: 0.001)

## Data Requirements

### ClickHouse Table Structure
- Numeric columns for feature analysis
- Optional timestamp column for time series analysis
- Aggregated data works best (pre-computed metrics, statistics, etc.)

### Recommended Data Preprocessing
- Remove or handle missing values appropriately
- Ensure consistent data types
- Consider feature scaling for neural networks
- Time-based sorting for sequential models

## Output Files

The pipeline generates several output files:

- `models/`: Trained model files and metadata
- `data_cache/`: Cached data and preprocessing artifacts
- `results/`: Final results, reports, and visualizations
- `anomaly_report_*.html`: Human-readable anomaly reports
- `pipeline_state.json`: Complete pipeline configuration and results

## Command Line Options

```bash
python main.py [OPTIONS]

Options:
  --table, -t TEXT              ClickHouse table name (required)
  --time-column TEXT            Timestamp column name
  --models [autoencoder|lstm|isolation_forest]
                               Models to use (default: autoencoder isolation_forest)
  --sequence-length INTEGER     Sequence length for LSTM (default: 10)
  --target-columns TEXT         Target columns for supervised learning
  --explore-only               Only explore data structure
  --config-file TEXT           Custom configuration file
  --output-dir TEXT            Output directory (default: ./results)
```

## Troubleshooting

### Connection Issues
- Verify ClickHouse server is running and accessible
- Check firewall settings and network connectivity
- Validate credentials in `.env` file

### Memory Issues
- Reduce batch size in configuration
- Use data sampling for large datasets
- Consider using data streaming for very large tables

### Model Training Issues
- Check for sufficient data (minimum 1000 samples recommended)
- Verify data preprocessing completed successfully
- Monitor training logs for convergence issues

## Advanced Usage

### Custom Model Parameters
```python
# Custom autoencoder
pipeline.train_autoencoder(
    X_train, 
    encoding_dim=64,  # Larger encoding dimension
    epochs=200,       # More training epochs
    batch_size=128    # Larger batch size
)

# Custom LSTM
pipeline.train_lstm(
    X_train, y_train,
    lstm_units=100,   # More LSTM units
    epochs=150
)
```

### Batch Processing
```python
# Process data in time windows
for start_date, end_date in time_windows:
    data = pipeline.load_data(
        'your_table',
        time_column='timestamp',
        start_time=start_date,
        end_time=end_date
    )
    anomalies = pipeline.detect_anomalies(data, 'autoencoder')
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## License

This project is licensed under the MIT License.
