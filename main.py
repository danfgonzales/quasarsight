"""
Main entry point for QuasarSight pipeline.
"""

import sys
import logging

from config import QuasarSightConfig
from pipeline import QuasarSightPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('quasarsight.log'),
        logging.StreamHandler(sys.stdout)
    ]
)


def main() -> None:
    """
    Main pipeline execution function.
    """
    # Create configuration (can be customized)
    config = QuasarSightConfig()
    
    # Create and execute pipeline
    pipeline = QuasarSightPipeline(config)
    pipeline.execute()


if __name__ == "__main__":
    main()
