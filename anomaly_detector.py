import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
import logging
import os
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

from data_connector import ClickHouseConnector
from data_preprocessor import DataPreprocessor
from anomaly_models import (
    AutoencoderAnomalyDetector, 
    LSTMAnomalyDetector, 
    IsolationForestAnomalyDetector,
    evaluate_anomaly_detection
)
from config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AnomalyDetectionPipeline:
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.db_connector = ClickHouseConnector()
        self.preprocessor = DataPreprocessor()
        self.models = {}
        self.results = {}
        
        os.makedirs(self.config.MODEL_SAVE_PATH, exist_ok=True)
        os.makedirs(self.config.DATA_CACHE_PATH, exist_ok=True)
    
    def connect_and_explore_data(self, table_name: str) -> Dict[str, Any]:
        logger.info("Testing database connection...")
        if not self.db_connector.test_connection():
            raise ConnectionError("Failed to connect to ClickHouse database")
        
        logger.info("Exploring database structure...")
        tables = self.db_connector.list_tables()
        logger.info(f"Available tables: {tables}")
        
        if table_name not in tables:
            logger.warning(f"Table '{table_name}' not found. Available tables: {tables}")
            return {'tables': tables, 'schema': None, 'sample_data': None}
        
        schema = self.db_connector.get_table_schema(table_name)
        logger.info(f"Schema for table '{table_name}':")
        logger.info(f"\n{schema}")
        
        sample_data = self.db_connector.get_sample_data(table_name, limit=100)
        logger.info(f"Sample data shape: {sample_data.shape}")
        
        return {
            'tables': tables,
            'schema': schema,
            'sample_data': sample_data,
            'data_analysis': self.preprocessor.analyze_data(sample_data) if not sample_data.empty else None
        }
    
    def load_data(self, table_name: str, time_column: Optional[str] = None,
                  start_time: Optional[str] = None, end_time: Optional[str] = None,
                  additional_filters: str = "", limit: Optional[int] = None) -> pd.DataFrame:
        
        logger.info(f"Loading data from table: {table_name}")
        
        if time_column and start_time and end_time:
            data = self.db_connector.get_data_with_time_range(
                table_name, time_column, start_time, end_time, additional_filters
            )
        else:
            query = f"SELECT * FROM {table_name}"
            if additional_filters:
                query += f" WHERE {additional_filters}"
            if limit:
                query += f" LIMIT {limit}"
            data = self.db_connector.execute_query(query)
        
        logger.info(f"Loaded data shape: {data.shape}")
        
        cache_path = os.path.join(self.config.DATA_CACHE_PATH, f"{table_name}_data.csv")
        data.to_csv(cache_path, index=False)
        logger.info(f"Data cached to: {cache_path}")
        
        return data
    
    def preprocess_data(self, data: pd.DataFrame, time_column: Optional[str] = None,
                       sequence_length: Optional[int] = None, 
                       target_columns: Optional[List[str]] = None) -> Tuple[pd.DataFrame, Optional[Tuple[np.ndarray, Optional[np.ndarray]]]]:
        
        logger.info("Starting data preprocessing...")
        
        processed_data, sequences = self.preprocessor.preprocess_pipeline(
            data, time_column, sequence_length, 
            target_columns[0] if target_columns else None
        )
        
        analysis = self.preprocessor.analyze_data(processed_data)
        logger.info(f"Processed data analysis: {analysis}")
        
        return processed_data, sequences
    
    def train_autoencoder(self, X_train: np.ndarray, X_val: Optional[np.ndarray] = None,
                         encoding_dim: int = 32, epochs: Optional[int] = None, 
                         batch_size: Optional[int] = None) -> Dict[str, Any]:
        
        epochs = epochs or self.config.EPOCHS
        batch_size = batch_size or self.config.BATCH_SIZE
        
        logger.info("Training Autoencoder model...")
        
        model = AutoencoderAnomalyDetector(
            input_dim=X_train.shape[1],
            encoding_dim=encoding_dim,
            learning_rate=self.config.LEARNING_RATE,
            threshold_percentile=self.config.ANOMALY_THRESHOLD * 100
        )
        
        training_results = model.train(X_train, X_val, epochs, batch_size)
        
        model_path = os.path.join(self.config.MODEL_SAVE_PATH, "autoencoder_model")
        model.save_model(model_path)
        
        plot_path = os.path.join(self.config.MODEL_SAVE_PATH, "autoencoder_training_history.png")
        model.plot_training_history(plot_path)
        
        self.models['autoencoder'] = model
        self.results['autoencoder'] = training_results
        
        return training_results
    
    def train_lstm(self, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
                   lstm_units: int = 50, epochs: Optional[int] = None, 
                   batch_size: Optional[int] = None) -> Dict[str, Any]:
        
        epochs = epochs or self.config.EPOCHS
        batch_size = batch_size or self.config.BATCH_SIZE
        
        logger.info("Training LSTM model...")
        
        model = LSTMAnomalyDetector(
            sequence_length=X_train.shape[1],
            n_features=X_train.shape[2],
            lstm_units=lstm_units,
            learning_rate=self.config.LEARNING_RATE,
            threshold_percentile=self.config.ANOMALY_THRESHOLD * 100
        )
        
        training_results = model.train(X_train, y_train, X_val, y_val, epochs, batch_size)
        
        model_path = os.path.join(self.config.MODEL_SAVE_PATH, "lstm_model")
        model.save_model(model_path)
        
        self.models['lstm'] = model
        self.results['lstm'] = training_results
        
        return training_results
    
    def train_isolation_forest(self, X_train: np.ndarray, 
                              contamination: float = 0.1) -> Dict[str, Any]:
        
        logger.info("Training Isolation Forest model...")
        
        model = IsolationForestAnomalyDetector(
            contamination=contamination,
            random_state=42
        )
        
        training_results = model.train(X_train)
        
        self.models['isolation_forest'] = model
        self.results['isolation_forest'] = training_results
        
        return training_results
    
    def detect_anomalies(self, data: pd.DataFrame, model_type: str = 'autoencoder',
                        sequences: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None) -> Dict[str, Any]:
        
        if model_type not in self.models:
            raise ValueError(f"Model '{model_type}' not trained. Available models: {list(self.models.keys())}")
        
        model = self.models[model_type]
        
        if model_type == 'autoencoder':
            X = data.select_dtypes(include=[np.number]).values
            anomalies, scores = model.predict_anomalies(X)
        
        elif model_type == 'lstm':
            if sequences is None:
                raise ValueError("Sequences required for LSTM anomaly detection")
            X, y = sequences
            if y is None:
                raise ValueError("Target values required for LSTM anomaly detection")
            anomalies, scores = model.predict_anomalies(X, y)
        
        elif model_type == 'isolation_forest':
            X = data.select_dtypes(include=[np.number]).values
            anomalies, scores = model.predict_anomalies(X)
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        results = {
            'anomalies': anomalies,
            'scores': scores,
            'n_anomalies': np.sum(anomalies),
            'anomaly_rate': np.mean(anomalies),
            'model_type': model_type
        }
        
        logger.info(f"Anomaly detection completed using {model_type}")
        logger.info(f"Detected {results['n_anomalies']} anomalies ({results['anomaly_rate']:.2%})")
        
        return results
    
    def evaluate_models(self, y_true: np.ndarray, test_data: pd.DataFrame,
                       test_sequences: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None) -> Dict[str, Any]:
        
        evaluation_results = {}
        
        for model_name in self.models.keys():
            try:
                detection_results = self.detect_anomalies(test_data, model_name, test_sequences)
                
                eval_results = evaluate_anomaly_detection(
                    y_true, detection_results['anomalies'], 
                    detection_results['scores'], model_name
                )
                
                evaluation_results[model_name] = eval_results
                
            except Exception as e:
                logger.error(f"Error evaluating {model_name}: {e}")
                evaluation_results[model_name] = {'error': str(e)}
        
        return evaluation_results
    
    def create_anomaly_report(self, data: pd.DataFrame, anomaly_results: Dict[str, Any],
                             time_column: Optional[str] = None) -> str:
        
        report_path = os.path.join(self.config.DATA_CACHE_PATH, f"anomaly_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html")
        
        anomalies = anomaly_results['anomalies']
        scores = anomaly_results['scores']
        
        anomaly_data = data.copy()
        anomaly_data['is_anomaly'] = anomalies
        anomaly_data['anomaly_score'] = scores
        
        html_content = f"""
        <html>
        <head>
            <title>Anomaly Detection Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .summary {{ background-color: #f0f0f0; padding: 15px; border-radius: 5px; }}
                .anomaly {{ background-color: #ffebee; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
            </style>
        </head>
        <body>
            <h1>Anomaly Detection Report</h1>
            
            <div class="summary">
                <h2>Summary</h2>
                <p><strong>Model Type:</strong> {anomaly_results['model_type']}</p>
                <p><strong>Total Records:</strong> {len(data)}</p>
                <p><strong>Anomalies Detected:</strong> {anomaly_results['n_anomalies']}</p>
                <p><strong>Anomaly Rate:</strong> {anomaly_results['anomaly_rate']:.2%}</p>
                <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
            
            <h2>Anomalous Records</h2>
        """
        
        anomalous_records = anomaly_data[anomaly_data['is_anomaly'] == 1]
        if len(anomalous_records) > 0:
            html_content += anomalous_records.to_html(classes='anomaly', escape=False)
        else:
            html_content += "<p>No anomalies detected.</p>"
        
        html_content += """
        </body>
        </html>
        """
        
        with open(report_path, 'w') as f:
            f.write(html_content)
        
        logger.info(f"Anomaly report saved to: {report_path}")
        return report_path
    
    def save_pipeline_state(self, filepath: str):
        state = {
            'config': {
                'ANOMALY_THRESHOLD': self.config.ANOMALY_THRESHOLD,
                'BATCH_SIZE': self.config.BATCH_SIZE,
                'EPOCHS': self.config.EPOCHS,
                'LEARNING_RATE': self.config.LEARNING_RATE
            },
            'feature_columns': self.preprocessor.feature_columns,
            'results': self.results,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2, default=str)
        
        logger.info(f"Pipeline state saved to: {filepath}")
    
    def run_full_pipeline(self, table_name: str, time_column: Optional[str] = None,
                         model_types: List[str] = ['autoencoder', 'isolation_forest'],
                         sequence_length: Optional[int] = None,
                         target_columns: Optional[List[str]] = None) -> Dict[str, Any]:
        
        logger.info("Starting full anomaly detection pipeline...")
        
        exploration_results = self.connect_and_explore_data(table_name)
        
        data = self.load_data(table_name)
        
        processed_data, sequences = self.preprocess_data(
            data, time_column, sequence_length, target_columns
        )
        
        numeric_data = processed_data.select_dtypes(include=[np.number]).values
        
        train_size = int(0.8 * len(numeric_data))
        X_train = numeric_data[:train_size]
        X_test = numeric_data[train_size:]
        
        training_results = {}
        
        if 'autoencoder' in model_types:
            training_results['autoencoder'] = self.train_autoencoder(X_train)
        
        if 'isolation_forest' in model_types:
            training_results['isolation_forest'] = self.train_isolation_forest(X_train)
        
        if 'lstm' in model_types and sequences is not None:
            X_seq, y_seq = sequences
            if y_seq is not None:
                train_seq_size = int(0.8 * len(X_seq))
                X_train_seq = X_seq[:train_seq_size]
                y_train_seq = y_seq[:train_seq_size]
                training_results['lstm'] = self.train_lstm(X_train_seq, y_train_seq)
        
        detection_results = {}
        for model_type in self.models.keys():
            test_data_df = pd.DataFrame(X_test, columns=self.preprocessor.feature_columns[:X_test.shape[1]])
            detection_results[model_type] = self.detect_anomalies(test_data_df, model_type, sequences)
        
        pipeline_state_path = os.path.join(self.config.DATA_CACHE_PATH, "pipeline_state.json")
        self.save_pipeline_state(pipeline_state_path)
        
        final_results = {
            'exploration': exploration_results,
            'training': training_results,
            'detection': detection_results,
            'pipeline_state_path': pipeline_state_path
        }
        
        logger.info("Full pipeline completed successfully!")
        return final_results
