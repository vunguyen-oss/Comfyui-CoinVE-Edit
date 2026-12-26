"""ComfyUI-CoinVE-Edit — Pure V3 custom node extension for ComfyUI v0.50+."""
from .nodes import CoinVEExtension, comfy_entrypoint

WEB_DIRECTORY = "./web"

__all__ = ["CoinVEExtension", "comfy_entrypoint", "WEB_DIRECTORY"]
