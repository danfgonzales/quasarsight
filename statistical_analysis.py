"""Statistical analysis module for quasar datasets."""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
import numpy as np
import pandas as pd
from scipy import stats
import logging

logger = logging.getLogger(__name__)


class StatisticalAnalyzer(ABC):
    """Base class for statistical analyzers."""
    
    @abstractmethod
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Perform statistical analysis."""
        pass


class DescriptiveStatisticsAnalyzer(StatisticalAnalyzer):
    """Computes basic descriptive statistics."""
    
    def __init__(self, key_columns: Optional[List[str]] = None) -> None:
        """Initialize descriptive statistics analyzer."""
        self.key_columns = key_columns or ['redshift', 'r', 'u', 'g', 'i', 'z', 'luminosity']
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Compute descriptive statistics for key quasar properties."""
        stats_dict: Dict[str, Any] = {}
        
        available_columns = [col for col in self.key_columns if col in df.columns]
        
        for col in available_columns:
            if df[col].dtype in [np.float64, np.int64]:
                col_data = df[col].dropna()
                if len(col_data) > 0:
                    stats_dict[col] = {
                        'mean': float(col_data.mean()),
                        'median': float(col_data.median()),
                        'std': float(col_data.std()),
                        'min': float(col_data.min()),
                        'max': float(col_data.max()),
                        'q25': float(col_data.quantile(0.25)),
                        'q75': float(col_data.quantile(0.75)),
                        'skewness': float(stats.skew(col_data)),
                        'kurtosis': float(stats.kurtosis(col_data))
                    }
        
        return stats_dict


class CorrelationAnalyzer(StatisticalAnalyzer):
    """Computes correlation matrices."""
    
    def __init__(self, correlation_columns: Optional[List[str]] = None) -> None:
        """Initialize correlation analyzer."""
        self.correlation_columns = correlation_columns or [
            'redshift', 'r', 'u', 'g', 'i', 'z', 'luminosity', 
            'u_g', 'g_r', 'r_i', 'i_z'
        ]
    
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute correlation matrix for quasar properties."""
        available_columns = [col for col in self.correlation_columns if col in df.columns]
        
        if len(available_columns) < 2:
            return pd.DataFrame()
        
        corr_matrix = df[available_columns].corr()
        return corr_matrix


class RedshiftDistributionAnalyzer(StatisticalAnalyzer):
    """Analyzes redshift distributions."""
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze the redshift distribution of quasars."""
        if 'redshift' not in df.columns:
            return {}
        
        z = df['redshift'].dropna()
        
        if len(z) == 0:
            return {}
        
        # Fit distribution
        try:
            # Try fitting a log-normal distribution
            log_z = np.log(z[z > 0])
            if len(log_z) > 0:
                mu, sigma = stats.norm.fit(log_z)
                
                # Kolmogorov-Smirnov test
                ks_stat, ks_pvalue = stats.kstest(z, 
                                                 lambda x: stats.lognorm.cdf(x, sigma, 
                                                                            scale=np.exp(mu)))
                
                analysis = {
                    'distribution_type': 'lognormal',
                    'parameters': {'mu': float(mu), 'sigma': float(sigma)},
                    'ks_statistic': float(ks_stat),
                    'ks_pvalue': float(ks_pvalue),
                    'mean_redshift': float(z.mean()),
                    'median_redshift': float(z.median()),
                    'redshift_range': [float(z.min()), float(z.max())]
                }
            else:
                analysis = self._basic_stats(z)
        except Exception as e:
            logger.warning(f"Error fitting redshift distribution: {str(e)}")
            analysis = self._basic_stats(z)
        
        return analysis
    
    def _basic_stats(self, z: pd.Series) -> Dict[str, Any]:
        """Compute basic statistics."""
        return {
            'mean_redshift': float(z.mean()),
            'median_redshift': float(z.median()),
            'redshift_range': [float(z.min()), float(z.max())]
        }


class LuminosityAnalyzer(StatisticalAnalyzer):
    """Analyzes luminosity distributions."""
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze quasar luminosity distribution."""
        if 'luminosity' not in df.columns:
            return {}
        
        lum = df['luminosity'].dropna()
        
        if len(lum) == 0:
            return {}
        
        # Fit power-law distribution
        try:
            log_lum = np.log10(lum[lum > 0])
            if len(log_lum) > 0:
                mu_lum, sigma_lum = stats.norm.fit(log_lum)
                
                analysis = {
                    'mean_log_luminosity': float(mu_lum),
                    'std_log_luminosity': float(sigma_lum),
                    'luminosity_range': [float(lum.min()), float(lum.max())],
                    'median_luminosity': float(lum.median())
                }
            else:
                analysis = {
                    'mean_luminosity': float(lum.mean()),
                    'median_luminosity': float(lum.median())
                }
        except Exception as e:
            logger.warning(f"Error analyzing luminosity: {str(e)}")
            analysis = {
                'mean_luminosity': float(lum.mean()),
                'median_luminosity': float(lum.median())
            }
        
        return analysis


class HubblesLawAnalyzer(StatisticalAnalyzer):
    """Analyzes redshift-luminosity relationships (Hubble's Law)."""
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze Hubble's Law relationship."""
        if 'redshift' not in df.columns or 'luminosity' not in df.columns:
            return {}
        
        # Select valid data points
        valid = df[['redshift', 'luminosity']].dropna()
        
        if len(valid) < 10:
            return {}
        
        z = valid['redshift'].values
        log_lum = np.log10(valid['luminosity'].values)
        
        # Fit linear relationship: log(luminosity) vs redshift
        try:
            # Linear fit
            slope, intercept, r_value, p_value, std_err = stats.linregress(z, log_lum)
            
            # Calculate Hubble constant estimate (simplified)
            # In practice, this requires proper distance measurements
            hubble_estimate = 70.0  # km/s/Mpc (placeholder)
            
            analysis = {
                'correlation_coefficient': float(r_value),
                'p_value': float(p_value),
                'slope': float(slope),
                'intercept': float(intercept),
                'std_error': float(std_err),
                'hubble_estimate': hubble_estimate,
                'n_points': len(valid)
            }
        except Exception as e:
            logger.warning(f"Error analyzing Hubble's Law: {str(e)}")
            analysis = {}
        
        return analysis


class AnomalyDetector(StatisticalAnalyzer):
    """Detects anomalous quasar observations."""
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, int]:
        """Detect anomalous quasar observations."""
        anomalies: Dict[str, int] = {}
        
        # Detect outliers in redshift
        if 'redshift' in df.columns:
            z = df['redshift'].dropna()
            if len(z) > 0:
                z_scores = np.abs(stats.zscore(z))
                high_z_outliers = len(df[z_scores > 3])
                anomalies['high_redshift_outliers'] = high_z_outliers
        
        # Detect unusual color combinations
        if all(col in df.columns for col in ['u_g', 'g_r']):
            unusual_colors = df[
                (df['u_g'] < -0.5) | (df['u_g'] > 2.0) |
                (df['g_r'] < -0.5) | (df['g_r'] > 2.0)
            ]
            anomalies['unusual_colors'] = len(unusual_colors)
        
        # Detect extremely bright or faint objects
        if 'r' in df.columns:
            r = df['r'].dropna()
            if len(r) > 0:
                bright_outliers = len(df[r < df['r'].quantile(0.01)])
                faint_outliers = len(df[r > df['r'].quantile(0.99)])
                anomalies['bright_outliers'] = bright_outliers
                anomalies['faint_outliers'] = faint_outliers
        
        return anomalies


class StatisticalAnalysisService:
    """Orchestrates multiple statistical analyzers."""
    
    def __init__(self) -> None:
        """Initialize with default analyzers."""
        self.analyzers: List[StatisticalAnalyzer] = [
            DescriptiveStatisticsAnalyzer(),
            CorrelationAnalyzer(),
            RedshiftDistributionAnalyzer(),
            LuminosityAnalyzer(),
            HubblesLawAnalyzer(),
            AnomalyDetector(),
        ]
    
    def add_analyzer(self, analyzer: StatisticalAnalyzer) -> None:
        """Add a custom analyzer."""
        self.analyzers.append(analyzer)
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Perform comprehensive statistical analysis on quasar data."""
        logger.info("Performing statistical analysis...")
        
        if df.empty:
            logger.warning("Empty dataframe provided for analysis")
            return {}
        
        results: Dict[str, Any] = {}
        
        # Run each analyzer
        analyzer_names = [
            'descriptive_stats',
            'correlations',
            'redshift_analysis',
            'luminosity_analysis',
            'hubble_analysis',
            'anomalies'
        ]
        
        for analyzer, name in zip(self.analyzers, analyzer_names):
            try:
                result = analyzer.analyze(df)
                results[name] = result
            except Exception as e:
                logger.warning(f"Error in {name} analyzer: {str(e)}")
                results[name] = {}
        
        logger.info("Statistical analysis complete")
        return results
    
    def save_results(self, results: Dict[str, Any], filepath: str) -> None:
        """Save statistical analysis results to a text file."""
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("QUASAR STATISTICAL ANALYSIS RESULTS\n")
            f.write("=" * 80 + "\n\n")
            
            # Descriptive statistics
            if 'descriptive_stats' in results:
                f.write("DESCRIPTIVE STATISTICS\n")
                f.write("-" * 80 + "\n")
                for col, stats_dict in results['descriptive_stats'].items():
                    f.write(f"\n{col.upper()}:\n")
                    for key, value in stats_dict.items():
                        f.write(f"  {key}: {value:.4f}\n")
                f.write("\n")
            
            # Redshift analysis
            if 'redshift_analysis' in results:
                f.write("REDSHIFT DISTRIBUTION ANALYSIS\n")
                f.write("-" * 80 + "\n")
                for key, value in results['redshift_analysis'].items():
                    f.write(f"{key}: {value}\n")
                f.write("\n")
            
            # Hubble's Law analysis
            if 'hubble_analysis' in results:
                f.write("HUBBLE'S LAW ANALYSIS\n")
                f.write("-" * 80 + "\n")
                for key, value in results['hubble_analysis'].items():
                    f.write(f"{key}: {value}\n")
                f.write("\n")
            
            # Anomalies
            if 'anomalies' in results:
                f.write("ANOMALY DETECTION\n")
                f.write("-" * 80 + "\n")
                for key, value in results['anomalies'].items():
                    f.write(f"{key}: {value}\n")
                f.write("\n")
        
        logger.info(f"Saved analysis results to {filepath}")


# Convenience function for backward compatibility
def perform_statistical_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    """Perform comprehensive statistical analysis (backward compatibility)."""
    service = StatisticalAnalysisService()
    return service.analyze(df)


def save_analysis_results(results: Dict[str, Any], 
                         filepath: str = 'results/statistical_analysis.txt') -> None:
    """Save statistical analysis results (backward compatibility)."""
    service = StatisticalAnalysisService()
    service.save_results(results, filepath)
