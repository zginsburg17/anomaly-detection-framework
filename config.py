import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    CLICKHOUSE_HOST = os.getenv('CLICKHOUSE_HOST', 'localhost')
    CLICKHOUSE_PORT = int(os.getenv('CLICKHOUSE_PORT', 9000))
    CLICKHOUSE_USER = os.getenv('CLICKHOUSE_USER', 'default')
    CLICKHOUSE_PASSWORD = os.getenv('CLICKHOUSE_PASSWORD', '')
    CLICKHOUSE_DATABASE = os.getenv('CLICKHOUSE_DATABASE', 'default')
    
    MODEL_SAVE_PATH = os.getenv('MODEL_SAVE_PATH', './models/')
    DATA_CACHE_PATH = os.getenv('DATA_CACHE_PATH', './data_cache/')
    
    ANOMALY_THRESHOLD = float(os.getenv('ANOMALY_THRESHOLD', 0.95))
    BATCH_SIZE = int(os.getenv('BATCH_SIZE', 32))
    EPOCHS = int(os.getenv('EPOCHS', 100))
    LEARNING_RATE = float(os.getenv('LEARNING_RATE', 0.001))
