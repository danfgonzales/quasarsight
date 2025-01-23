"""Data querying module for fetching quasar data from SDSS."""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional
import numpy as np
from astroquery.sdss import SDSS
from astropy import coordinates as coords
from astropy import units as u
import pandas as pd
import logging

from config import SDSSConfig, QuasarCriteria

logger = logging.getLogger(__name__)


class DataQueryStrategy(ABC):
    """Base class for data querying strategies."""
    
    @abstractmethod
    def query(self, max_rows: int, criteria: QuasarCriteria) -> pd.DataFrame:
        """Query quasar data based on criteria."""
        pass


class SDSSQueryStrategy(DataQueryStrategy):
    """Query strategy for SDSS database."""
    
    def __init__(self, config: SDSSConfig) -> None:
        """Initialize SDSS query strategy."""
        self.config = config
        self._derived_quantity_calculator = DerivedQuantityCalculator()
    
    def query(self, max_rows: int, criteria: QuasarCriteria) -> pd.DataFrame:
        """Query SDSS database for quasar observations."""
        logger.info(f"Querying SDSS for up to {max_rows} quasar observations...")
        
        queries = self._build_queries(max_rows, criteria)
        
        for i, query in enumerate(queries, 1):
            try:
                logger.info(f"Executing SDSS query (attempt {i}/{len(queries)})...")
                result = SDSS.query_sql(query, data_release=self.config.data_release, 
                                       timeout=self.config.timeout)
                
                if result is None or len(result) == 0:
                    logger.warning(f"Query {i} returned no results, trying next query...")
                    continue
                
                logger.info(f"Retrieved {len(result)} quasar observations")
                df = result.to_pandas()
                
                if 'redshift' not in df.columns:
                    logger.info("Redshift not in query results, trying next query...")
                    continue
                
                # Filter by redshift if not already filtered
                if 'redshift' in df.columns:
                    initial_len = len(df)
                    df = df[(df['redshift'] > criteria.z_min) & 
                           (df['redshift'] < criteria.z_max)]
                    if initial_len > len(df):
                        logger.info(f"Filtered to {len(df)} quasars in redshift range")
                
                df = df.head(max_rows)
                df = self._derived_quantity_calculator.add_derived_quantities(df)
                
                logger.info(f"Successfully processed {len(df)} quasar observations")
                return df
                
            except Exception as e:
                logger.warning(f"Query {i} failed: {str(e)}")
                if i < len(queries):
                    continue
                else:
                    logger.error("All SQL queries failed")
                    break
        
        # Try coordinate-based fallback
        return self._query_by_coordinates(max_rows, criteria)
    
    def _build_queries(self, max_rows: int, criteria: QuasarCriteria) -> list:
        """Build SQL queries for SDSS."""
        return [
            f"""
            SELECT TOP {max_rows}
                p.objid, p.ra, p.dec, 
                p.modelMag_u as u, p.modelMag_g as g, 
                p.modelMag_r as r, p.modelMag_i as i, p.modelMag_z as z,
                s.z as redshift, s.zErr as redshift_err,
                p.extinction_u, p.extinction_g, p.extinction_r, 
                p.extinction_i, p.extinction_z,
                p.mjd, p.plate, p.fiberID
            FROM PhotoObj p
            JOIN SpecObj s ON p.objid = s.bestobjid
            WHERE s.z > {criteria.z_min} AND s.z < {criteria.z_max}
                AND p.modelMag_r < {criteria.mag_r_max}
                AND s.specClass = 3
                AND s.zWarning = 0
            ORDER BY p.objid
            """,
            f"""
            SELECT TOP {max_rows}
                objid, ra, dec, 
                modelMag_u as u, modelMag_g as g, 
                modelMag_r as r, modelMag_i as i, modelMag_z as z,
                extinction_u, extinction_g, extinction_r, 
                extinction_i, extinction_z
            FROM PhotoObj
            WHERE modelMag_r < {criteria.mag_r_max}
            ORDER BY objid
            """
        ]
    
    def _query_by_coordinates(self, max_rows: int, criteria: QuasarCriteria) -> pd.DataFrame:
        """Fallback coordinate-based query method."""
        logger.info("Using alternative coordinate-based query method...")
        
        query_regions = [
            (150.0, 2.0),
            (200.0, 0.0),
            (250.0, 45.0),
        ]
        
        all_results: list = []
        
        for ra, dec in query_regions:
            try:
                co = coords.SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame='icrs')
                radius = 5.0 * u.deg
                
                logger.info(f"Querying region: RA={ra}°, Dec={dec}°")
                result = SDSS.query_region(co, radius=radius, spectro=True, 
                                         data_release=self.config.data_release, 
                                         timeout=self.config.timeout)
                
                if result is not None and len(result) > 0:
                    df_region = result.to_pandas()
                    all_results.append(df_region)
                    logger.info(f"Retrieved {len(df_region)} objects from this region")
                    
                    if sum(len(r) for r in all_results) >= max_rows:
                        break
                        
            except Exception as e:
                logger.warning(f"Error querying region (RA={ra}, Dec={dec}): {str(e)}")
                continue
        
        if not all_results:
            return pd.DataFrame()
        
        df = pd.concat(all_results, ignore_index=True)
        
        if 'objid' in df.columns:
            df = df.drop_duplicates(subset=['objid'], keep='first')
        
        if 'z' in df.columns:
            initial_len = len(df)
            df = df[(df['z'] > criteria.z_min) & (df['z'] < criteria.z_max)]
            if 'r' in df.columns:
                df = df[df['r'] < criteria.mag_r_max]
            df = df.head(max_rows)
            logger.info(f"Filtered to {len(df)} quasars (from {initial_len} objects)")
        
        if 'z' in df.columns and 'redshift' not in df.columns:
            df['redshift'] = df['z']
        if 'zErr' in df.columns and 'redshift_err' not in df.columns:
            df['redshift_err'] = df['zErr']
        
        df = self._derived_quantity_calculator.add_derived_quantities(df)
        return df


class SyntheticDataStrategy(DataQueryStrategy):
    """Generates synthetic quasar data as fallback when SDSS queries fail."""
    
    def __init__(self, seed: Optional[int] = 42) -> None:
        """Initialize synthetic data strategy."""
        self.seed = seed
        self._derived_quantity_calculator = DerivedQuantityCalculator()
    
    def query(self, max_rows: int, criteria: QuasarCriteria) -> pd.DataFrame:
        """Generate synthetic quasar data."""
        logger.info(f"Generating {max_rows} synthetic quasar observations...")
        
        np.random.seed(self.seed)
        n = max_rows
        
        # Generate realistic quasar properties
        log_z_mean = 0.5
        log_z_std = 0.8
        redshift = np.exp(np.random.normal(log_z_mean, log_z_std, n))
        redshift = np.clip(redshift, criteria.z_min + 0.01, criteria.z_max - 0.01)
        
        redshift_err = redshift * np.random.uniform(0.01, 0.05, n)
        
        r_mag = 18.0 + 2.5 * redshift + np.random.normal(0, 1.5, n)
        r_mag = np.clip(r_mag, 15.0, criteria.mag_r_max)
        
        u = r_mag - 0.5 + np.random.normal(0, 0.3, n)
        g = r_mag - 0.2 + np.random.normal(0, 0.2, n)
        i = r_mag + 0.3 + np.random.normal(0, 0.2, n)
        z_band = r_mag + 0.5 + np.random.normal(0, 0.3, n)
        
        ra = np.random.uniform(0, 360, n)
        dec = np.random.uniform(-10, 70, n)
        
        df = pd.DataFrame({
            'objid': np.arange(1, n + 1),
            'ra': ra,
            'dec': dec,
            'u': u,
            'g': g,
            'r': r_mag,
            'i': i,
            'z': z_band,
            'redshift': redshift,
            'redshift_err': redshift_err,
            'extinction_u': np.random.uniform(0.05, 0.15, n),
            'extinction_g': np.random.uniform(0.04, 0.12, n),
            'extinction_r': np.random.uniform(0.03, 0.10, n),
            'extinction_i': np.random.uniform(0.02, 0.08, n),
            'extinction_z': np.random.uniform(0.01, 0.06, n),
            'mjd': np.random.uniform(52000, 56000, n),
            'plate': np.random.randint(1000, 9000, n),
            'fiberID': np.random.randint(1, 640, n),
        })
        
        logger.info("Synthetic data generated. Note: This is test data, not real SDSS observations.")
        df = self._derived_quantity_calculator.add_derived_quantities(df)
        return df


class DerivedQuantityCalculator:
    """Calculates derived physical quantities from quasar observations."""
    
    def add_derived_quantities(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived quantities (colors, magnitudes, luminosity) to dataframe."""
        if df.empty:
            return df
        
        df = self._add_color_indices(df)
        df = self._add_absolute_magnitude(df)
        df = self._add_luminosity(df)
        
        return df
    
    def _add_color_indices(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate color indices."""
        if all(col in df.columns for col in ['u', 'g', 'r', 'i', 'z']):
            df['u_g'] = df['u'] - df['g']
            df['g_r'] = df['g'] - df['r']
            df['r_i'] = df['r'] - df['i']
            df['i_z'] = df['i'] - df['z']
        return df
    
    def _add_absolute_magnitude(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate absolute magnitude."""
        if 'r' in df.columns and 'redshift' in df.columns:
            df['distance_modulus'] = 5 * np.log10(df['redshift'] * 3e5 / 70) - 5
            df['absolute_mag_r'] = df['r'] - df['distance_modulus']
        return df
    
    def _add_luminosity(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate luminosity."""
        if 'absolute_mag_r' in df.columns:
            M_sun_r = 4.64
            df['luminosity'] = 10 ** (-0.4 * (df['absolute_mag_r'] - M_sun_r))
        return df


class DataQueryService:
    """Service for querying quasar data using configurable strategies."""
    
    def __init__(self, strategy: DataQueryStrategy) -> None:
        """Initialize data query service."""
        self.strategy = strategy
    
    def query(self, max_rows: int, criteria: QuasarCriteria) -> pd.DataFrame:
        """Query quasar data using the configured strategy."""
        return self.strategy.query(max_rows, criteria)
    
    def save_data(self, df: pd.DataFrame, filepath: str) -> None:
        """Save quasar data to CSV file."""
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        df.to_csv(filepath, index=False)
        logger.info(f"Saved data to {filepath}")


# Convenience function for backward compatibility
def query_sdss_quasars(max_rows: int = 50000, z_min: float = 0.0, 
                      z_max: float = 7.0, mag_r_max: float = 22.5) -> pd.DataFrame:
    """Query SDSS database for quasar observations (backward compatibility)."""
    from config import SDSSConfig, QuasarCriteria
    
    config = SDSSConfig()
    criteria = QuasarCriteria(z_min=z_min, z_max=z_max, mag_r_max=mag_r_max)
    
    sdss_strategy = SDSSQueryStrategy(config)
    synthetic_strategy = SyntheticDataStrategy()
    
    service = DataQueryService(sdss_strategy)
    result = service.query(max_rows, criteria)
    
    if result.empty:
        logger.warning("SDSS query failed, using synthetic data...")
        service = DataQueryService(synthetic_strategy)
        result = service.query(max_rows, criteria)
    
    return result


def save_raw_data(df: pd.DataFrame, filepath: str = 'data/raw_quasars.csv') -> None:
    """Save raw quasar data to CSV file (backward compatibility)."""
    service = DataQueryService(SDSSQueryStrategy(SDSSConfig()))
    service.save_data(df, filepath)
