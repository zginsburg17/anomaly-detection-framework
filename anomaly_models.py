import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, Any, List
import logging
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AutoencoderAnomalyDetector:
    def __init__(self, input_dim: int, encoding_dim: int = 32, 
                 learning_rate: float = 0.001, threshold_percentile: float = 95):
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.learning_rate = learning_rate
        self.threshold_percentile = threshold_percentile
        self.model = None
        self.threshold = None
        self.history = None
        
    def build_model(self):
        input_layer = keras.Input(shape=(self.input_dim,))
        
        encoded = layers.Dense(128, activation='relu')(input_layer)
        encoded = layers.Dropout(0.2)(encoded)
        encoded = layers.Dense(64, activation='relu')(encoded)
        encoded = layers.Dropout(0.2)(encoded)
        encoded = layers.Dense(self.encoding_dim, activation='relu')(encoded)
        
        decoded = layers.Dense(64, activation='relu')(encoded)
        decoded = layers.Dropout(0.2)(decoded)
        decoded = layers.Dense(128, activation='relu')(decoded)
        decoded = layers.Dropout(0.2)(decoded)
        decoded = layers.Dense(self.input_dim, activation='linear')(decoded)
        
        self.model = keras.Model(input_layer, decoded)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )
        
        logger.info(f"Autoencoder model built with input_dim={self.input_dim}, encoding_dim={self.encoding_dim}")
        return self.model
    
    def train(self, X_train: np.ndarray, X_val: Optional[np.ndarray] = None, 
              epochs: int = 100, batch_size: int = 32, verbose: int = 1) -> Dict[str, Any]:
        
        if self.model is None:
            self.build_model()
        
        if self.model is None:
            raise ValueError("Failed to build model")
        
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            )
        ]
        
        validation_data = (X_val, X_val) if X_val is not None else None
        
        self.history = self.model.fit(
            X_train, X_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=verbose
        )
        
        reconstruction_errors = self.get_reconstruction_errors(X_train)
        self.threshold = np.percentile(reconstruction_errors, self.threshold_percentile)
        
        logger.info(f"Training completed. Anomaly threshold set to: {self.threshold:.6f}")
        
        return {
            'final_loss': self.history.history['loss'][-1],
            'final_val_loss': self.history.history.get('val_loss', [None])[-1],
            'threshold': self.threshold,
            'epochs_trained': len(self.history.history['loss'])
        }
    
    def get_reconstruction_errors(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model must be trained before getting reconstruction errors")
        
        predictions = self.model.predict(X, verbose=0)
        errors = np.mean(np.square(X - predictions), axis=1)
        return errors
    
    def predict_anomalies(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        errors = self.get_reconstruction_errors(X)
        anomalies = (errors > self.threshold).astype(int)
        return anomalies, errors
    
    def plot_training_history(self, save_path: Optional[str] = None):
        if self.history is None:
            logger.warning("No training history available")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        ax1.plot(self.history.history['loss'], label='Training Loss')
        if 'val_loss' in self.history.history:
            ax1.plot(self.history.history['val_loss'], label='Validation Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        
        ax2.plot(self.history.history['mae'], label='Training MAE')
        if 'val_mae' in self.history.history:
            ax2.plot(self.history.history['val_mae'], label='Validation MAE')
        ax2.set_title('Model MAE')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('MAE')
        ax2.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training history plot saved to {save_path}")
        
        return fig
    
    def save_model(self, filepath: str):
        if self.model is None:
            raise ValueError("No model to save")
        
        if not filepath.endswith(('.keras', '.h5')):
            filepath = filepath + '.keras'
        
        self.model.save(filepath)
        
        metadata = {
            'input_dim': self.input_dim,
            'encoding_dim': self.encoding_dim,
            'learning_rate': self.learning_rate,
            'threshold_percentile': self.threshold_percentile,
            'threshold': self.threshold
        }
        
        import json
        with open(f"{filepath}_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Model and metadata saved to {filepath}")
    
    def load_model(self, filepath: str):
        if not filepath.endswith(('.keras', '.h5')):
            filepath = filepath + '.keras'
        
        self.model = keras.models.load_model(filepath)
        
        import json
        try:
            with open(f"{filepath}_metadata.json", 'r') as f:
                metadata = json.load(f)
            
            self.input_dim = metadata['input_dim']
            self.encoding_dim = metadata['encoding_dim']
            self.learning_rate = metadata['learning_rate']
            self.threshold_percentile = metadata['threshold_percentile']
            self.threshold = metadata['threshold']
            
            logger.info(f"Model and metadata loaded from {filepath}")
        except FileNotFoundError:
            logger.warning("Metadata file not found, only model loaded")


class LSTMAnomalyDetector:
    def __init__(self, sequence_length: int, n_features: int, 
                 lstm_units: int = 50, learning_rate: float = 0.001,
                 threshold_percentile: float = 95):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.lstm_units = lstm_units
        self.learning_rate = learning_rate
        self.threshold_percentile = threshold_percentile
        self.model = None
        self.threshold = None
        self.history = None
    
    def build_model(self):
        input_layer = keras.Input(shape=(self.sequence_length, self.n_features))
        
        lstm1 = layers.LSTM(self.lstm_units, return_sequences=True)(input_layer)
        dropout1 = layers.Dropout(0.2)(lstm1)
        
        lstm2 = layers.LSTM(self.lstm_units, return_sequences=False)(dropout1)
        dropout2 = layers.Dropout(0.2)(lstm2)
        
        dense1 = layers.Dense(50, activation='relu')(dropout2)
        dropout3 = layers.Dropout(0.2)(dense1)
        
        output = layers.Dense(self.n_features, activation='linear')(dropout3)
        
        self.model = keras.Model(input_layer, output)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )
        
        logger.info(f"LSTM model built with sequence_length={self.sequence_length}, n_features={self.n_features}")
        return self.model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
              epochs: int = 100, batch_size: int = 32, verbose: int = 1) -> Dict[str, Any]:
        
        if self.model is None:
            self.build_model()
        
        if self.model is None:
            raise ValueError("Failed to build model")
        
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=15,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=7,
                min_lr=1e-7
            )
        ]
        
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=verbose
        )
        
        if self.model is None:
            raise ValueError("Model must be trained before getting predictions")
        predictions = self.model.predict(X_train, verbose=0)
        errors = np.mean(np.square(y_train - predictions), axis=1)
        self.threshold = np.percentile(errors, self.threshold_percentile)
        
        logger.info(f"LSTM training completed. Anomaly threshold set to: {self.threshold:.6f}")
        
        return {
            'final_loss': self.history.history['loss'][-1],
            'final_val_loss': self.history.history.get('val_loss', [None])[-1],
            'threshold': self.threshold,
            'epochs_trained': len(self.history.history['loss'])
        }
    
    def predict_anomalies(self, X: np.ndarray, y_true: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise ValueError("Model must be trained before making predictions")
        predictions = self.model.predict(X, verbose=0)
        errors = np.mean(np.square(y_true - predictions), axis=1)
        anomalies = (errors > self.threshold).astype(int)
        return anomalies, errors
    
    def save_model(self, filepath: str):
        if self.model is None:
            raise ValueError("No model to save")
        
        if not filepath.endswith(('.keras', '.h5')):
            filepath = filepath + '.keras'
        
        self.model.save(filepath)
        
        metadata = {
            'sequence_length': self.sequence_length,
            'n_features': self.n_features,
            'lstm_units': self.lstm_units,
            'learning_rate': self.learning_rate,
            'threshold_percentile': self.threshold_percentile,
            'threshold': self.threshold
        }
        
        import json
        with open(f"{filepath}_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"LSTM model and metadata saved to {filepath}")


class IsolationForestAnomalyDetector:
    def __init__(self, contamination: float = 0.1, random_state: int = 42):
        from sklearn.ensemble import IsolationForest
        self.contamination = contamination
        self.random_state = random_state
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1
        )
        self.is_fitted = False
    
    def train(self, X_train: np.ndarray) -> Dict[str, Any]:
        self.model.fit(X_train)
        self.is_fitted = True
        
        anomaly_scores = self.model.decision_function(X_train)
        predictions = self.model.predict(X_train)
        
        n_anomalies = np.sum(predictions == -1)
        anomaly_rate = n_anomalies / len(X_train)
        
        logger.info(f"Isolation Forest training completed. Detected {n_anomalies} anomalies ({anomaly_rate:.2%})")
        
        return {
            'n_anomalies': n_anomalies,
            'anomaly_rate': anomaly_rate,
            'mean_anomaly_score': np.mean(anomaly_scores),
            'std_anomaly_score': np.std(anomaly_scores)
        }
    
    def predict_anomalies(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        predictions = self.model.predict(X)
        scores = self.model.decision_function(X)
        
        anomalies = (predictions == -1).astype(int)
        return anomalies, scores


def evaluate_anomaly_detection(y_true: np.ndarray, y_pred: np.ndarray, 
                              scores: np.ndarray, model_name: str = "Model") -> Dict[str, Any]:
    from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
    
    if len(np.unique(y_true)) > 1:
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        auc = roc_auc_score(y_true, scores)
    else:
        precision = recall = f1 = auc = None
        logger.warning("Cannot compute metrics: only one class present in y_true")
    
    results = {
        'model_name': model_name,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc_score': auc,
        'n_anomalies_detected': np.sum(y_pred),
        'n_true_anomalies': np.sum(y_true),
        'total_samples': len(y_true)
    }
    
    logger.info(f"{model_name} Evaluation Results:")
    for key, value in results.items():
        if value is not None:
            logger.info(f"  {key}: {value}")
    
    return results
