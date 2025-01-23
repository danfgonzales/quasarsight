"""Configuration settings for QuasarSight pipeline."""

from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class SDSSConfig:
    """Configuration for SDSS database queries."""
    max_rows: int = 50000
    data_release: int = 17
    timeout: int = 300


@dataclass
class QuasarCriteria:
    """Selection criteria for quasar observations."""
    z_min: float = 0.0
    z_max: float = 7.0
    mag_r_max: float = 22.5


@dataclass
class ProcessingConfig:
    """Configuration for data processing."""
    outlier_threshold: float = 3.0
    min_observations: int = 3


@dataclass
class OutputConfig:
    """Configuration for output directories."""
    data_dir: str = 'data'
    plots_dir: str = 'plots'
    results_dir: str = 'results'


@dataclass
class VisualizationConfig:
    """Configuration for visualizations."""
    figure_dpi: int = 300
    figure_format: str = 'png'
    style: str = 'seaborn-v0_8-darkgrid'


@dataclass
class QuasarSightConfig:
    """Main configuration class aggregating all configuration components."""
    sdss: SDSSConfig = None
    quasar_criteria: QuasarCriteria = None
    processing: ProcessingConfig = None
    output: OutputConfig = None
    visualization: VisualizationConfig = None
    
    def __post_init__(self) -> None:
        """Initialize default configurations if not provided."""
        if self.sdss is None:
            self.sdss = SDSSConfig()
        if self.quasar_criteria is None:
            self.quasar_criteria = QuasarCriteria()
        if self.processing is None:
            self.processing = ProcessingConfig()
        if self.output is None:
            self.output = OutputConfig()
        if self.visualization is None:
            self.visualization = VisualizationConfig()
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'QuasarSightConfig':
        """Create configuration from dictionary."""
        return cls(
            sdss=SDSSConfig(**config_dict.get('sdss', {})),
            quasar_criteria=QuasarCriteria(**config_dict.get('quasar_criteria', {})),
            processing=ProcessingConfig(**config_dict.get('processing', {})),
            output=OutputConfig(**config_dict.get('output', {})),
            visualization=VisualizationConfig(**config_dict.get('visualization', {}))
        )


# Default configuration instance for backward compatibility
_default_config = QuasarSightConfig()

SDSS_CONFIG = {
    'max_rows': _default_config.sdss.max_rows,
    'data_release': _default_config.sdss.data_release,
    'timeout': _default_config.sdss.timeout,
}

QUASAR_CRITERIA = {
    'z_min': _default_config.quasar_criteria.z_min,
    'z_max': _default_config.quasar_criteria.z_max,
    'mag_r_max': _default_config.quasar_criteria.mag_r_max,
}

PROCESSING_CONFIG = {
    'outlier_threshold': _default_config.processing.outlier_threshold,
    'min_observations': _default_config.processing.min_observations,
}

OUTPUT_CONFIG = {
    'data_dir': _default_config.output.data_dir,
    'plots_dir': _default_config.output.plots_dir,
    'results_dir': _default_config.output.results_dir,
}

VIZ_CONFIG = {
    'figure_dpi': _default_config.visualization.figure_dpi,
    'figure_format': _default_config.visualization.figure_format,
    'style': _default_config.visualization.style,
}
