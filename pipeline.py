"""Pipeline orchestrator for QuasarSight."""

from __future__ import annotations
from typing import Optional, Dict, Any
import os
import logging
from datetime import datetime
import pandas as pd

from config import QuasarSightConfig
from data_query import DataQueryService, SDSSQueryStrategy, SyntheticDataStrategy
from data_preprocessing import DataPreprocessor
from statistical_analysis import StatisticalAnalysisService
from visualization import VisualizationService

logger = logging.getLogger(__name__)


class QuasarSightPipeline:
    """Main pipeline orchestrator for QuasarSight."""
    
    def __init__(self, config: Optional[QuasarSightConfig] = None) -> None:
        """Initialize pipeline."""
        self.config = config or QuasarSightConfig()
        self._setup_services()
        self._create_output_directories()
    
    def _setup_services(self) -> None:
        """Setup all service components."""
        # Data query service with fallback strategy
        sdss_strategy = SDSSQueryStrategy(self.config.sdss)
        synthetic_strategy = SyntheticDataStrategy()
        
        # Try SDSS first, fallback to synthetic
        self.query_service = DataQueryService(sdss_strategy)
        self.synthetic_service = DataQueryService(synthetic_strategy)
        
        # Preprocessing service
        self.preprocessor = DataPreprocessor(self.config.processing)
        
        # Analysis service
        self.analysis_service = StatisticalAnalysisService()
        
        # Visualization service
        self.viz_service = VisualizationService(
            self.config.output.plots_dir,
            self.config.visualization
        )
    
    def _create_output_directories(self) -> None:
        """Create output directories if they don't exist."""
        directories = [
            self.config.output.data_dir,
            self.config.output.plots_dir,
            self.config.output.results_dir
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            logger.info(f"Created/verified directory: {directory}")
    
    def execute(self) -> Dict[str, Any]:
        """Execute the complete pipeline."""
        logger.info("=" * 80)
        logger.info("QUASARSIGHT PIPELINE - Starting Execution")
        logger.info("=" * 80)
        logger.info(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        try:
            # Step 1: Query data
            df_raw = self._query_data()
            
            if df_raw.empty:
                logger.error("No data retrieved. Exiting pipeline.")
                return {}
            
            # Step 2: Preprocess data
            df_processed = self._preprocess_data(df_raw)
            
            if df_processed.empty:
                logger.error("No data remaining after preprocessing. Exiting pipeline.")
                return {}
            
            # Step 3: Statistical analysis
            analysis_results = self._analyze_data(df_processed)
            
            # Step 4: Create visualizations
            self._create_visualizations(df_processed, analysis_results)
            
            # Final summary
            self._log_summary(df_raw, df_processed)
            
            return {
                'raw_data': df_raw,
                'processed_data': df_processed,
                'analysis_results': analysis_results
            }
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {str(e)}", exc_info=True)
            raise
    
    def _query_data(self) -> pd.DataFrame:
        """Query quasar data from SDSS or generate synthetic data."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 1: Querying SDSS Database")
        logger.info("=" * 80)
        
        result = self.query_service.query(
            self.config.sdss.max_rows,
            self.config.quasar_criteria
        )
        
        if result.empty:
            logger.warning("SDSS query failed, using synthetic data...")
            result = self.synthetic_service.query(
                self.config.sdss.max_rows,
                self.config.quasar_criteria
            )
        
        logger.info(f"Retrieved {len(result)} quasar observations")
        
        # Save raw data
        raw_data_path = os.path.join(
            self.config.output.data_dir,
            'raw_quasars.csv'
        )
        self.query_service.save_data(result, raw_data_path)
        
        return result
    
    def _preprocess_data(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """Preprocess quasar data."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 2: Preprocessing Data")
        logger.info("=" * 80)
        
        df_processed = self.preprocessor.preprocess(df_raw)
        
        logger.info(f"Processed dataset contains {len(df_processed)} observations")
        
        # Save processed data
        processed_data_path = os.path.join(
            self.config.output.data_dir,
            'processed_quasars.csv'
        )
        self.preprocessor.save_processed_data(df_processed, processed_data_path)
        
        return df_processed
    
    def _analyze_data(self, df_processed: pd.DataFrame) -> Dict[str, Any]:
        """Perform statistical analysis."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 3: Performing Statistical Analysis")
        logger.info("=" * 80)
        
        analysis_results = self.analysis_service.analyze(df_processed)
        
        # Save analysis results
        results_path = os.path.join(
            self.config.output.results_dir,
            'statistical_analysis.txt'
        )
        self.analysis_service.save_results(analysis_results, results_path)
        
        return analysis_results
    
    def _create_visualizations(self, df_processed: pd.DataFrame, 
                              analysis_results: Dict[str, Any]) -> None:
        """Create visualizations."""
        logger.info("\n" + "=" * 80)
        logger.info("STEP 4: Creating Visualizations")
        logger.info("=" * 80)
        
        self.viz_service.create_all_visualizations(df_processed, analysis_results)
    
    def _log_summary(self, df_raw: pd.DataFrame, df_processed: pd.DataFrame) -> None:
        """Log execution summary."""
        logger.info("\n" + "=" * 80)
        logger.info("PIPELINE EXECUTION COMPLETE")
        logger.info("=" * 80)
        logger.info(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"\nSummary:")
        logger.info(f"  - Raw observations: {len(df_raw)}")
        logger.info(f"  - Processed observations: {len(df_processed)}")
        if len(df_raw) > 0:
            logger.info(f"  - Data retention: {100*len(df_processed)/len(df_raw):.1f}%")
        logger.info(f"\nOutput files:")
        logger.info(f"  - Raw data: {os.path.join(self.config.output.data_dir, 'raw_quasars.csv')}")
        logger.info(f"  - Processed data: {os.path.join(self.config.output.data_dir, 'processed_quasars.csv')}")
        logger.info(f"  - Analysis results: {os.path.join(self.config.output.results_dir, 'statistical_analysis.txt')}")
        logger.info(f"  - Visualizations: {self.config.output.plots_dir}/")
        logger.info("=" * 80)

