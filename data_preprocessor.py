import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from typing import Tuple, List, Optional, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.imputers = {}
        self.feature_columns = []
        
    def analyze_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        analysis = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': df.select_dtypes(include=['object', 'category']).columns.tolist(),
            'datetime_columns': df.select_dtypes(include=['datetime64']).columns.tolist(),
            'memory_usage': df.memory_usage(deep=True).sum(),
            'duplicates': df.duplicated().sum()
        }
        
        for col in analysis['numeric_columns']:
            analysis[f'{col}_stats'] = {
                'mean': df[col].mean(),
                'std': df[col].std(),
                'min': df[col].min(),
                'max': df[col].max(),
                'median': df[col].median(),
                'skewness': df[col].skew(),
                'kurtosis': df[col].kurtosis()
            }
        
        return analysis
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'mean') -> pd.DataFrame:
        df_processed = df.copy()
        
        numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
        categorical_columns = df_processed.select_dtypes(include=['object', 'category']).columns
        
        if len(numeric_columns) > 0:
            if 'numeric_imputer' not in self.imputers:
                self.imputers['numeric_imputer'] = SimpleImputer(strategy=strategy)
                df_processed[numeric_columns] = self.imputers['numeric_imputer'].fit_transform(df_processed[numeric_columns])
            else:
                df_processed[numeric_columns] = self.imputers['numeric_imputer'].transform(df_processed[numeric_columns])
        
        if len(categorical_columns) > 0:
            if 'categorical_imputer' not in self.imputers:
                self.imputers['categorical_imputer'] = SimpleImputer(strategy='most_frequent')
                df_processed[categorical_columns] = self.imputers['categorical_imputer'].fit_transform(df_processed[categorical_columns])
            else:
                df_processed[categorical_columns] = self.imputers['categorical_imputer'].transform(df_processed[categorical_columns])
        
        return df_processed
    
    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df_processed = df.copy()
        categorical_columns = df_processed.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_columns:
            if col not in self.encoders:
                self.encoders[col] = LabelEncoder()
                df_processed[col] = self.encoders[col].fit_transform(df_processed[col].astype(str))
            else:
                df_processed[col] = self.encoders[col].transform(df_processed[col].astype(str))
        
        return df_processed
    
    def scale_features(self, df: pd.DataFrame, method: str = 'standard') -> pd.DataFrame:
        df_processed = df.copy()
        numeric_columns = df_processed.select_dtypes(include=[np.number]).columns
        
        if len(numeric_columns) == 0:
            return df_processed
        
        if method == 'standard':
            if 'scaler' not in self.scalers:
                self.scalers['scaler'] = StandardScaler()
                df_processed[numeric_columns] = self.scalers['scaler'].fit_transform(df_processed[numeric_columns])
            else:
                df_processed[numeric_columns] = self.scalers['scaler'].transform(df_processed[numeric_columns])
        elif method == 'minmax':
            if 'scaler' not in self.scalers:
                self.scalers['scaler'] = MinMaxScaler()
                df_processed[numeric_columns] = self.scalers['scaler'].fit_transform(df_processed[numeric_columns])
            else:
                df_processed[numeric_columns] = self.scalers['scaler'].transform(df_processed[numeric_columns])
        
        return df_processed
    
    def create_time_features(self, df: pd.DataFrame, time_column: str) -> pd.DataFrame:
        df_processed = df.copy()
        
        if time_column not in df_processed.columns:
            logger.warning(f"Time column '{time_column}' not found in dataframe")
            return df_processed
        
        df_processed[time_column] = pd.to_datetime(df_processed[time_column])
        
        df_processed[f'{time_column}_hour'] = df_processed[time_column].dt.hour
        df_processed[f'{time_column}_day'] = df_processed[time_column].dt.day
        df_processed[f'{time_column}_month'] = df_processed[time_column].dt.month
        df_processed[f'{time_column}_year'] = df_processed[time_column].dt.year
        df_processed[f'{time_column}_dayofweek'] = df_processed[time_column].dt.dayofweek
        df_processed[f'{time_column}_dayofyear'] = df_processed[time_column].dt.dayofyear
        df_processed[f'{time_column}_quarter'] = df_processed[time_column].dt.quarter
        
        return df_processed
    
    def create_rolling_features(self, df: pd.DataFrame, columns: List[str], 
                              windows: List[int] = [3, 7, 14, 30]) -> pd.DataFrame:
        df_processed = df.copy()
        
        for col in columns:
            if col not in df_processed.columns:
                continue
                
            for window in windows:
                df_processed[f'{col}_rolling_mean_{window}'] = df_processed[col].rolling(window=window).mean()
                df_processed[f'{col}_rolling_std_{window}'] = df_processed[col].rolling(window=window).std()
                df_processed[f'{col}_rolling_min_{window}'] = df_processed[col].rolling(window=window).min()
                df_processed[f'{col}_rolling_max_{window}'] = df_processed[col].rolling(window=window).max()
        
        return df_processed
    
    def prepare_sequences(self, df: pd.DataFrame, sequence_length: int, 
                         target_column: Optional[str] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if target_column and target_column in df.columns:
            features = df.drop(columns=[target_column]).values
            targets = df[target_column].values
        else:
            features = df.values
            targets = None
        
        X = []
        y = [] if targets is not None else None
        
        for i in range(len(features) - sequence_length + 1):
            X.append(features[i:(i + sequence_length)])
            if targets is not None:
                y.append(targets[i + sequence_length - 1])
        
        X = np.array(X)
        y = np.array(y) if y is not None else None
        
        return X, y
    
    def preprocess_pipeline(self, df: pd.DataFrame, time_column: Optional[str] = None,
                           sequence_length: Optional[int] = None,
                           target_column: Optional[str] = None) -> Tuple[pd.DataFrame, Optional[Tuple[np.ndarray, Optional[np.ndarray]]]]:
        
        logger.info("Starting data preprocessing pipeline")
        
        df_processed = self.handle_missing_values(df)
        logger.info("Missing values handled")
        
        if time_column:
            df_processed = self.create_time_features(df_processed, time_column)
            logger.info("Time features created")
        
        df_processed = self.encode_categorical_features(df_processed)
        logger.info("Categorical features encoded")
        
        df_processed = self.scale_features(df_processed)
        logger.info("Features scaled")
        
        self.feature_columns = df_processed.columns.tolist()
        
        sequences = None
        if sequence_length:
            sequences = self.prepare_sequences(df_processed, sequence_length, target_column)
            logger.info("Sequences prepared")
        
        logger.info("Data preprocessing pipeline completed")
        return df_processed, sequences
