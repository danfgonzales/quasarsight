"""Visualization module for quasar data analysis."""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats
import os
import logging

from config import VisualizationConfig

logger = logging.getLogger(__name__)


class Plotter(ABC):
    """Base class for plotters."""
    
    def __init__(self, output_dir: str, config: VisualizationConfig) -> None:
        """Initialize plotter."""
        self.output_dir = output_dir
        self.config = config
        os.makedirs(output_dir, exist_ok=True)
    
    @abstractmethod
    def plot(self, df: pd.DataFrame, **kwargs: Any) -> None:
        """Create and save plot."""
        pass
    
    def _save_plot(self, filename: str) -> None:
        """Save current plot to file."""
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, bbox_inches='tight', dpi=self.config.figure_dpi)
        plt.close()
        logger.info(f"Saved plot: {filepath}")


class RedshiftDistributionPlotter(Plotter):
    """Plotter for redshift distribution plots."""
    
    def plot(self, df: pd.DataFrame, **kwargs: Any) -> None:
        """Plot redshift distribution histogram and cumulative distribution."""
        if 'redshift' not in df.columns:
            logger.warning("Redshift column not found, skipping plot")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        z = df['redshift'].dropna()
        
        # Histogram
        axes[0].hist(z, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
        axes[0].set_xlabel('Redshift (z)', fontsize=12)
        axes[0].set_ylabel('Number of Quasars', fontsize=12)
        axes[0].set_title('Redshift Distribution of Quasars', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Add statistics
        mean_z = z.mean()
        median_z = z.median()
        axes[0].axvline(mean_z, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_z:.2f}')
        axes[0].axvline(median_z, color='green', linestyle='--', linewidth=2, label=f'Median: {median_z:.2f}')
        axes[0].legend()
        
        # Cumulative distribution
        sorted_z = np.sort(z)
        cumulative = np.arange(1, len(sorted_z) + 1) / len(sorted_z)
        axes[1].plot(sorted_z, cumulative, linewidth=2, color='steelblue')
        axes[1].set_xlabel('Redshift (z)', fontsize=12)
        axes[1].set_ylabel('Cumulative Fraction', fontsize=12)
        axes[1].set_title('Cumulative Redshift Distribution', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        self._save_plot('redshift_distribution.png')


class LuminosityDistributionPlotter(Plotter):
    """Plotter for luminosity distribution plots."""
    
    def plot(self, df: pd.DataFrame, **kwargs: Any) -> None:
        """Plot luminosity distribution."""
        if 'luminosity' not in df.columns:
            logger.warning("Luminosity column not found, skipping plot")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        lum = df['luminosity'].dropna()
        log_lum = np.log10(lum[lum > 0])
        
        # Linear scale histogram
        axes[0].hist(lum, bins=50, edgecolor='black', alpha=0.7, color='coral')
        axes[0].set_xlabel('Luminosity (L/L_sun)', fontsize=12)
        axes[0].set_ylabel('Number of Quasars', fontsize=12)
        axes[0].set_title('Luminosity Distribution', fontsize=14, fontweight='bold')
        axes[0].set_yscale('log')
        axes[0].grid(True, alpha=0.3)
        
        # Log scale histogram
        axes[1].hist(log_lum, bins=50, edgecolor='black', alpha=0.7, color='coral')
        axes[1].set_xlabel('log10(Luminosity)', fontsize=12)
        axes[1].set_ylabel('Number of Quasars', fontsize=12)
        axes[1].set_title('Log Luminosity Distribution', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        self._save_plot('luminosity_distribution.png')


class HubblesLawPlotter(Plotter):
    """Plotter for Hubble's Law plots."""
    
    def plot(self, df: pd.DataFrame, **kwargs: Any) -> None:
        """Plot Hubble's Law: redshift vs luminosity/distance."""
        if 'redshift' not in df.columns or 'luminosity' not in df.columns:
            logger.warning("Required columns not found, skipping Hubble's Law plot")
            return
        
        valid = df[['redshift', 'luminosity']].dropna()
        if len(valid) < 10:
            logger.warning("Insufficient data for Hubble's Law plot")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        z = valid['redshift'].values
        log_lum = np.log10(valid['luminosity'].values)
        
        # Redshift vs Log Luminosity
        axes[0].scatter(z, log_lum, alpha=0.5, s=10, color='purple')
        axes[0].set_xlabel('Redshift (z)', fontsize=12)
        axes[0].set_ylabel('log10(Luminosity)', fontsize=12)
        axes[0].set_title("Hubble's Law: Redshift vs Luminosity", fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Add linear fit
        try:
            slope, intercept, r_value, p_value, std_err = stats.linregress(z, log_lum)
            z_fit = np.linspace(z.min(), z.max(), 100)
            log_lum_fit = slope * z_fit + intercept
            axes[0].plot(z_fit, log_lum_fit, 'r--', linewidth=2, 
                        label=f'Fit: r={r_value:.3f}')
            axes[0].legend()
        except Exception as e:
            logger.warning(f"Could not fit line: {str(e)}")
        
        # Redshift vs Magnitude (distance indicator)
        if 'r' in valid.columns:
            r_mag = valid['r'].values
            axes[1].scatter(z, r_mag, alpha=0.5, s=10, color='teal')
            axes[1].set_xlabel('Redshift (z)', fontsize=12)
            axes[1].set_ylabel('r-band Magnitude', fontsize=12)
            axes[1].set_title("Redshift vs Apparent Magnitude", fontsize=14, fontweight='bold')
            axes[1].grid(True, alpha=0.3)
            axes[1].invert_yaxis()
        
        plt.tight_layout()
        self._save_plot('hubbles_law.png')


class ColorColorPlotter(Plotter):
    """Plotter for color-color diagrams."""
    
    def plot(self, df: pd.DataFrame, **kwargs: Any) -> None:
        """Plot color-color diagram (u-g vs g-r) for quasar classification."""
        if not all(col in df.columns for col in ['u_g', 'g_r']):
            logger.warning("Color columns not found, skipping color-color diagram")
            return
        
        valid = df[['u_g', 'g_r']].dropna()
        if len(valid) < 10:
            return
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        scatter = ax.scatter(valid['g_r'], valid['u_g'], 
                           c=df.loc[valid.index, 'redshift'] if 'redshift' in df.columns else None,
                           alpha=0.6, s=20, cmap='viridis')
        ax.set_xlabel('g - r (color)', fontsize=12)
        ax.set_ylabel('u - g (color)', fontsize=12)
        ax.set_title('Quasar Color-Color Diagram', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        if 'redshift' in df.columns:
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Redshift', fontsize=12)
        
        plt.tight_layout()
        self._save_plot('color_color_diagram.png')


class MagnitudeDistributionPlotter(Plotter):
    """Plotter for magnitude distributions."""
    
    def plot(self, df: pd.DataFrame, **kwargs: Any) -> None:
        """Plot magnitude distributions for all bands."""
        magnitude_columns = ['u', 'g', 'r', 'i', 'z']
        magnitude_columns = [col for col in magnitude_columns if col in df.columns]
        
        if not magnitude_columns:
            logger.warning("No magnitude columns found")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for idx, col in enumerate(magnitude_columns):
            if idx < len(axes):
                mag = df[col].dropna()
                axes[idx].hist(mag, bins=50, edgecolor='black', alpha=0.7, 
                              color=plt.cm.viridis(idx / len(magnitude_columns)))
                axes[idx].set_xlabel(f'{col.upper()}-band Magnitude', fontsize=10)
                axes[idx].set_ylabel('Number of Quasars', fontsize=10)
                axes[idx].set_title(f'{col.upper()}-band Distribution', fontsize=12, fontweight='bold')
                axes[idx].invert_xaxis()
                axes[idx].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(len(magnitude_columns), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        self._save_plot('magnitude_distributions.png')


class CorrelationHeatmapPlotter(Plotter):
    """Plotter for correlation heatmaps."""
    
    def plot(self, df: pd.DataFrame, **kwargs: Any) -> None:
        """Plot correlation heatmap for quasar properties."""
        correlation_columns = ['redshift', 'r', 'u', 'g', 'i', 'z', 'luminosity', 
                              'u_g', 'g_r', 'r_i', 'i_z']
        correlation_columns = [col for col in correlation_columns if col in df.columns]
        
        if len(correlation_columns) < 2:
            logger.warning("Insufficient columns for correlation heatmap")
            return
        
        corr_matrix = df[correlation_columns].corr()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
        ax.set_title('Quasar Properties Correlation Matrix', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        self._save_plot('correlation_heatmap.png')


class StatisticalSummaryPlotter(Plotter):
    """Plotter for statistical summary plots."""
    
    def plot(self, df: pd.DataFrame, results: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        """Create a summary plot with key statistical findings."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Redshift distribution with fit
        if 'redshift' in df.columns:
            z = df['redshift'].dropna()
            axes[0, 0].hist(z, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='black')
            if results and 'redshift_analysis' in results and 'parameters' in results['redshift_analysis']:
                params = results['redshift_analysis']['parameters']
                z_fit = np.linspace(z.min(), z.max(), 100)
                try:
                    pdf = stats.lognorm.pdf(z_fit, params['sigma'], scale=np.exp(params['mu']))
                    axes[0, 0].plot(z_fit, pdf, 'r-', linewidth=2, label='Fitted Distribution')
                    axes[0, 0].legend()
                except:
                    pass
            axes[0, 0].set_xlabel('Redshift')
            axes[0, 0].set_ylabel('Density')
            axes[0, 0].set_title('Redshift Distribution with Fit')
            axes[0, 0].grid(True, alpha=0.3)
        
        # Luminosity vs Redshift
        if 'redshift' in df.columns and 'luminosity' in df.columns:
            valid = df[['redshift', 'luminosity']].dropna()
            if len(valid) > 0:
                axes[0, 1].scatter(valid['redshift'], np.log10(valid['luminosity']), 
                                 alpha=0.3, s=5, color='purple')
                axes[0, 1].set_xlabel('Redshift')
                axes[0, 1].set_ylabel('log10(Luminosity)')
                axes[0, 1].set_title("Hubble's Law Relationship")
                axes[0, 1].grid(True, alpha=0.3)
        
        # Add text summary
        axes[1, 0].axis('off')
        summary_text = "STATISTICAL SUMMARY\n" + "=" * 40 + "\n\n"
        
        if results:
            if 'descriptive_stats' in results and 'redshift' in results['descriptive_stats']:
                z_stats = results['descriptive_stats']['redshift']
                summary_text += f"Redshift Statistics:\n"
                summary_text += f"  Mean: {z_stats['mean']:.3f}\n"
                summary_text += f"  Median: {z_stats['median']:.3f}\n"
                summary_text += f"  Range: [{z_stats['min']:.3f}, {z_stats['max']:.3f}]\n\n"
            
            if 'hubble_analysis' in results:
                hubble = results['hubble_analysis']
                if 'correlation_coefficient' in hubble:
                    summary_text += f"Hubble's Law Analysis:\n"
                    summary_text += f"  Correlation: {hubble['correlation_coefficient']:.3f}\n"
                    summary_text += f"  P-value: {hubble['p_value']:.2e}\n\n"
            
            if 'anomalies' in results:
                summary_text += "Anomalies Detected:\n"
                for key, value in results['anomalies'].items():
                    summary_text += f"  {key}: {value}\n"
        
        axes[1, 0].text(0.1, 0.5, summary_text, fontsize=10, 
                       verticalalignment='center', family='monospace')
        
        # Correlation key relationships
        if results and 'correlations' in results and not results['correlations'].empty:
            corr = results['correlations']
            if 'redshift' in corr.index and 'luminosity' in corr.columns:
                key_corrs = {
                    'Redshift-Luminosity': corr.loc['redshift', 'luminosity'],
                }
                if 'r' in corr.index:
                    key_corrs['Redshift-Magnitude'] = corr.loc['redshift', 'r']
                
                axes[1, 1].barh(list(key_corrs.keys()), list(key_corrs.values()), 
                               color='teal', alpha=0.7)
                axes[1, 1].set_xlabel('Correlation Coefficient')
                axes[1, 1].set_title('Key Correlations')
                axes[1, 1].grid(True, alpha=0.3, axis='x')
                axes[1, 1].axvline(0, color='black', linewidth=0.8)
        
        plt.tight_layout()
        self._save_plot('statistical_summary.png')


class VisualizationService:
    """Orchestrates multiple plotters to create all visualizations."""
    
    def __init__(self, output_dir: str, config: VisualizationConfig) -> None:
        """Initialize visualization service."""
        self.output_dir = output_dir
        self.config = config
        self._setup_style()
        self._plotters: List[Plotter] = []
        self._initialize_plotters()
    
    def _setup_style(self) -> None:
        """Setup matplotlib and seaborn style."""
        sns.set_style("darkgrid")
        plt.rcParams['figure.dpi'] = self.config.figure_dpi
        plt.rcParams['savefig.dpi'] = self.config.figure_dpi
    
    def _initialize_plotters(self) -> None:
        """Initialize default plotters."""
        self._plotters = [
            RedshiftDistributionPlotter(self.output_dir, self.config),
            LuminosityDistributionPlotter(self.output_dir, self.config),
            HubblesLawPlotter(self.output_dir, self.config),
            ColorColorPlotter(self.output_dir, self.config),
            MagnitudeDistributionPlotter(self.output_dir, self.config),
            CorrelationHeatmapPlotter(self.output_dir, self.config),
        ]
    
    def add_plotter(self, plotter: Plotter) -> None:
        """Add a custom plotter."""
        self._plotters.append(plotter)
    
    def create_all_visualizations(self, df: pd.DataFrame, 
                                  results: Optional[Dict[str, Any]] = None) -> None:
        """Create all standard visualizations for quasar analysis."""
        logger.info("Creating visualizations...")
        
        # Create standard plots
        for plotter in self._plotters:
            try:
                plotter.plot(df)
            except Exception as e:
                logger.warning(f"Error creating plot with {plotter.__class__.__name__}: {str(e)}")
        
        # Create summary plot if results provided
        if results:
            summary_plotter = StatisticalSummaryPlotter(self.output_dir, self.config)
            try:
                summary_plotter.plot(df, results=results)
            except Exception as e:
                logger.warning(f"Error creating summary plot: {str(e)}")
        
        logger.info(f"All visualizations saved to {self.output_dir}")


# Convenience function for backward compatibility
def create_all_visualizations(df: pd.DataFrame, results: Optional[Dict[str, Any]] = None, 
                              output_dir: str = 'plots') -> None:
    """Create all standard visualizations (backward compatibility)."""
    config = VisualizationConfig()
    service = VisualizationService(output_dir, config)
    service.create_all_visualizations(df, results)
