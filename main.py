#!/usr/bin/env python3

import argparse
import logging
import sys
from typing import List, Optional
import json

from anomaly_detector import AnomalyDetectionPipeline
from config import Config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description='Anomaly Detection Pipeline for ClickHouse Data')
    
    parser.add_argument('--table', '-t', required=True, 
                       help='ClickHouse table name to analyze')
    parser.add_argument('--time-column', 
                       help='Name of the timestamp column for time-based analysis')
    parser.add_argument('--models', nargs='+', 
                       choices=['autoencoder', 'lstm', 'isolation_forest'],
                       default=['autoencoder', 'isolation_forest'],
                       help='Models to train and use for anomaly detection')
    parser.add_argument('--sequence-length', type=int, default=10,
                       help='Sequence length for LSTM model (if used)')
    parser.add_argument('--target-columns', nargs='+',
                       help='Target columns for supervised learning (if applicable)')
    parser.add_argument('--explore-only', action='store_true',
                       help='Only explore the data structure without training models')
    parser.add_argument('--config-file',
                       help='Path to custom configuration file')
    parser.add_argument('--output-dir', default='./results',
                       help='Directory to save results and models')
    
    args = parser.parse_args()
    
    try:
        config = Config()
        if args.config_file:
            logger.info(f"Loading custom configuration from {args.config_file}")
        
        if args.output_dir:
            config.MODEL_SAVE_PATH = f"{args.output_dir}/models/"
            config.DATA_CACHE_PATH = f"{args.output_dir}/data/"
        
        pipeline = AnomalyDetectionPipeline(config)
        
        if args.explore_only:
            logger.info("Running data exploration only...")
            results = pipeline.connect_and_explore_data(args.table)
            
            print("\n" + "="*50)
            print("DATA EXPLORATION RESULTS")
            print("="*50)
            
            print(f"\nAvailable tables: {results['tables']}")
            
            if results['schema'] is not None:
                print(f"\nTable schema:")
                print(results['schema'])
            
            if results['sample_data'] is not None:
                print(f"\nSample data (first 5 rows):")
                print(results['sample_data'].head())
                
                if results['data_analysis']:
                    print(f"\nData analysis:")
                    analysis = results['data_analysis']
                    print(f"Shape: {analysis['shape']}")
                    print(f"Numeric columns: {analysis['numeric_columns']}")
                    print(f"Categorical columns: {analysis['categorical_columns']}")
                    print(f"Missing values: {analysis['missing_values']}")
        
        else:
            logger.info("Running full anomaly detection pipeline...")
            results = pipeline.run_full_pipeline(
                table_name=args.table,
                time_column=args.time_column,
                model_types=args.models,
                sequence_length=args.sequence_length if 'lstm' in args.models else None,
                target_columns=args.target_columns
            )
            
            print("\n" + "="*50)
            print("ANOMALY DETECTION RESULTS")
            print("="*50)
            
            for model_name, detection_result in results['detection'].items():
                print(f"\n{model_name.upper()} MODEL:")
                print(f"  Anomalies detected: {detection_result['n_anomalies']}")
                print(f"  Anomaly rate: {detection_result['anomaly_rate']:.2%}")
            
            results_file = f"{args.output_dir}/final_results.json"
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            print(f"\nDetailed results saved to: {results_file}")
            print(f"Models saved to: {config.MODEL_SAVE_PATH}")
            print(f"Data cache saved to: {config.DATA_CACHE_PATH}")
    
    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
