"""Robust parquet file loader with column detection."""

import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class ParquetLoader:
    """Loads parquet files and detects available columns."""
    
    def __init__(self):
        self.loaded_files = {}
        
    def load_file(self, file_path: str) -> pd.DataFrame:
        """Load a parquet file and cache the result."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Parquet file not found: {file_path}")
        
        if file_path not in self.loaded_files:
            logger.info(f"Loading parquet file: {file_path}")
            df = pd.read_parquet(file_path)
            self.loaded_files[file_path] = df
            logger.info(f"Loaded {len(df)} rows from {file_path}")
            
        return self.loaded_files[file_path]
    
    def detect_columns(self, file_path: str) -> Dict[str, Any]:
        """Detect and analyze columns in a parquet file."""
        df = self.load_file(file_path)
        
        column_info = {
            'file_path': file_path,
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'columns': {}
        }
        
        for col in df.columns:
            col_data = df[col]
            column_info['columns'][col] = {
                'dtype': str(col_data.dtype),
                'non_null_count': col_data.count(),
                'null_count': col_data.isnull().sum(),
                'unique_count': col_data.nunique(),
                'sample_values': col_data.dropna().head(3).tolist() if not col_data.empty else []
            }
            
            # Detect potential text columns
            if col_data.dtype == 'object':
                text_samples = col_data.dropna().astype(str)
                if len(text_samples) > 0:
                    avg_length = text_samples.str.len().mean()
                    max_length = text_samples.str.len().max()
                    column_info['columns'][col]['avg_text_length'] = avg_length
                    column_info['columns'][col]['max_text_length'] = max_length
                    column_info['columns'][col]['likely_text_column'] = avg_length > 10
        
        return column_info
    
    def print_column_summary(self, file_paths: List[str]) -> None:
        """Print a summary of columns detected in parquet files."""
        for file_path in file_paths:
            abs_path = Path(file_path).resolve()
            file_size = abs_path.stat().st_size if abs_path.exists() else 0
            info = self.detect_columns(file_path)
            print(f"\nFile: {abs_path}")
            print(f"   Size: {file_size:,} bytes")
            print(f"   Rows: {info['total_rows']:,}")
            print(f"   Columns: {info['total_columns']}")
            
            # Show text columns
            text_columns = []
            for col, col_info in info['columns'].items():
                if col_info.get('likely_text_column', False):
                    avg_len = col_info.get('avg_text_length', 0)
                    text_columns.append(f"{col} (avg: {avg_len:.0f} chars)")
            
            if text_columns:
                print(f"   Text columns: {', '.join(text_columns)}")
            else:
                print("   Text columns: None detected")
                
            # Show sample values for first few columns
            print("   Sample columns:")
            for i, (col, col_info) in enumerate(info['columns'].items()):
                if i >= 3:  # Limit to first 3 columns
                    break
                samples = col_info['sample_values']
                sample_str = str(samples[0])[:50] + "..." if samples else "N/A"
                print(f"     {col}: {sample_str}")
    
    def get_text_columns(self, file_path: str) -> List[str]:
        """Get list of columns that likely contain text data."""
        info = self.detect_columns(file_path)
        text_columns = []
        
        for col, col_info in info['columns'].items():
            if col_info.get('likely_text_column', False):
                text_columns.append(col)
                
        return text_columns
