"""Data preprocessing module for cleaning and preparing quasar datasets."""

from __future__ import annotations
from typing import List
import pandas as pd
import numpy as np
from scipy import stats
import logging

from config import ProcessingConfig

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Handles data cleaning and preprocessing for quasar observations."""
    
    def __init__(self, config: ProcessingConfig) -> None:
        """Initialize data preprocessor."""
        self.config = config
        self._critical_columns: List[str] = ['redshift', 'r']
        self._magnitude_columns: List[str] = ['u', 'g', 'r', 'i', 'z']
    
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean data, handle missing values, remove outliers."""
        logger.info(f"Starting preprocessing of {len(df)} observations...")
        
        if df.empty:
            logger.warning("Empty dataframe provided for preprocessing")
            return df
        
        df_clean = df.copy()
        initial_len = len(df_clean)
        
        # Apply preprocessing steps
        df_clean = self.handle_missing_values(df_clean)
        df_clean = self.filter_invalid_redshifts(df_clean)
        df_clean = self.remove_outliers(df_clean)
        df_clean = self.filter_min_observations(df_clean)
        df_clean = self.add_quality_flags(df_clean)
        
        final_len = len(df_clean)
        removed = initial_len - final_len
        
        logger.info(f"Preprocessing complete: {final_len} observations remaining")
        if initial_len > 0:
            logger.info(f"Removed {removed} observations ({100*removed/initial_len:.1f}%)")
        
        return df_clean
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataframe."""
        logger.info("Handling missing values...")
        
        # For critical columns, remove rows with missing values
        critical_cols = [col for col in self._critical_columns if col in df.columns]
        if critical_cols:
            initial_len = len(df)
            df = df.dropna(subset=critical_cols)
            removed = initial_len - len(df)
            if removed > 0:
                logger.info(f"Removed {removed} rows with missing critical values")
        
        # For magnitude columns, fill with median if less than 50% missing
        for col in self._magnitude_columns:
            if col in df.columns:
                missing_pct = df[col].isna().sum() / len(df) if len(df) > 0 else 0
                if 0 < missing_pct < 0.5:
                    median_val = df[col].median()
                    filled_count = df[col].isna().sum()
                    df[col].fillna(median_val, inplace=True)
                    logger.info(f"Filled {filled_count} missing values in {col} with median")
        
        return df
    
    def filter_invalid_redshifts(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter out invalid redshift values."""
        if 'redshift' not in df.columns:
            return df
        
        initial_len = len(df)
        
        # Remove negative redshifts and extremely high redshifts
        df = df[(df['redshift'] > 0) & (df['redshift'] < 10)]
        
        # Remove redshifts with very high errors (relative error > 50%)
        if 'redshift_err' in df.columns:
            relative_error = df['redshift_err'] / df['redshift']
            df = df[relative_error < 0.5]
        
        removed = initial_len - len(df)
        if removed > 0:
            logger.info(f"Removed {removed} observations with invalid redshifts")
        
        return df
    
    def remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove statistical outliers using z-score method."""
        threshold = self.config.outlier_threshold
        logger.info(f"Removing outliers (threshold: {threshold} sigma)...")
        
        outlier_columns = ['redshift', 'r', 'u', 'g', 'i', 'z']
        outlier_columns = [col for col in outlier_columns if col in df.columns]
        
        if not outlier_columns:
            return df
        
        initial_len = len(df)
        
        # Calculate z-scores
        numeric_data = df[outlier_columns].select_dtypes(include=[np.number])
        z_scores = np.abs(stats.zscore(numeric_data, nan_policy='omit'))
        
        # Create mask for non-outliers
        outlier_mask = (z_scores < threshold).all(axis=1)
        df = df[outlier_mask]
        
        removed = initial_len - len(df)
        if removed > 0:
            logger.info(f"Removed {removed} outlier observations")
        
        return df
    
    def filter_min_observations(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter quasars with insufficient observations."""
        magnitude_columns = [col for col in self._magnitude_columns if col in df.columns]
        
        if not magnitude_columns:
            return df
        
        # Count valid observations per row
        valid_obs = df[magnitude_columns].notna().sum(axis=1)
        df = df[valid_obs >= self.config.min_observations]
        
        return df
    
    def add_quality_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add quality flags to the dataframe."""
        # Add quality score based on number of valid measurements
        magnitude_columns = [col for col in self._magnitude_columns if col in df.columns]
        
        if magnitude_columns:
            df['quality_score'] = df[magnitude_columns].notna().sum(axis=1) / len(magnitude_columns)
            df['quality_flag'] = pd.cut(df['quality_score'], 
                                       bins=[0, 0.6, 0.8, 1.0],
                                       labels=['Low', 'Medium', 'High'])
        
        # Add redshift quality flag
        if 'redshift_err' in df.columns and 'redshift' in df.columns:
            relative_error = df['redshift_err'] / df['redshift']
            df['redshift_quality'] = pd.cut(relative_error,
                                            bins=[0, 0.01, 0.05, 1.0],
                                            labels=['High', 'Medium', 'Low'])
        
        return df
    
    def save_processed_data(self, df: pd.DataFrame, filepath: str) -> None:
        """Save processed quasar data to CSV file."""
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        df.to_csv(filepath, index=False)
        logger.info(f"Saved processed data to {filepath}")


# Convenience function for backward compatibility
def preprocess_quasar_data(df: pd.DataFrame, outlier_threshold: float = 3.0, 
                           min_observations: int = 3) -> pd.DataFrame:
    """Preprocess quasar data (backward compatibility)."""
    config = ProcessingConfig(
        outlier_threshold=outlier_threshold,
        min_observations=min_observations
    )
    preprocessor = DataPreprocessor(config)
    return preprocessor.preprocess(df)


def save_processed_data(df: pd.DataFrame, filepath: str = 'data/processed_quasars.csv') -> None:
    """Save processed quasar data to CSV file (backward compatibility)."""
    config = ProcessingConfig()
    preprocessor = DataPreprocessor(config)
    preprocessor.save_processed_data(df, filepath)
