"""Water droplet detection, tracking and gate-based counting package."""

from .config import DropletConfig
from .pipeline import process_video

__all__ = ["DropletConfig", "process_video"]
