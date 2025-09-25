import pandas as pd
from clickhouse_driver import Client
from typing import Optional, Dict, Any, List
import logging
from config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ClickHouseConnector:
    def __init__(self):
        self.client = Client(
            host=Config.CLICKHOUSE_HOST,
            port=Config.CLICKHOUSE_PORT,
            user=Config.CLICKHOUSE_USER,
            password=Config.CLICKHOUSE_PASSWORD,
            database=Config.CLICKHOUSE_DATABASE
        )
        
    def test_connection(self) -> bool:
        try:
            result = self.client.execute('SELECT 1')
            logger.info("ClickHouse connection successful")
            return True
        except Exception as e:
            logger.error(f"ClickHouse connection failed: {e}")
            return False
    
    def get_table_schema(self, table_name: str) -> pd.DataFrame:
        query = f"DESCRIBE TABLE {table_name}"
        try:
            result = self.client.execute(query)
            columns = ['name', 'type', 'default_type', 'default_expression', 'comment', 'codec_expression', 'ttl_expression']
            return pd.DataFrame(result, columns=columns)
        except Exception as e:
            logger.error(f"Error getting schema for table {table_name}: {e}")
            return pd.DataFrame()
    
    def list_tables(self) -> List[str]:
        query = "SHOW TABLES"
        try:
            result = self.client.execute(query)
            return [row[0] for row in result]
        except Exception as e:
            logger.error(f"Error listing tables: {e}")
            return []
    
    def execute_query(self, query: str, params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        try:
            if params:
                result = self.client.execute(query, params)
            else:
                result = self.client.execute(query)
            
            columns = [col[0] for col in self.client.execute(f"SELECT * FROM ({query}) LIMIT 0").description] if hasattr(self.client.execute(f"SELECT * FROM ({query}) LIMIT 0"), 'description') else None
            
            if columns:
                return pd.DataFrame(result, columns=columns)
            else:
                return pd.DataFrame(result)
        except Exception as e:
            logger.error(f"Error executing query: {e}")
            return pd.DataFrame()
    
    def get_sample_data(self, table_name: str, limit: int = 1000) -> pd.DataFrame:
        query = f"SELECT * FROM {table_name} LIMIT {limit}"
        return self.execute_query(query)
    
    def get_data_with_time_range(self, table_name: str, time_column: str, 
                                start_time: str, end_time: str, 
                                additional_filters: str = "") -> pd.DataFrame:
        query = f"""
        SELECT * FROM {table_name} 
        WHERE {time_column} >= '{start_time}' 
        AND {time_column} <= '{end_time}'
        {additional_filters}
        ORDER BY {time_column}
        """
        return self.execute_query(query)
