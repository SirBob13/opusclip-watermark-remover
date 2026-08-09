# Optional models

The base project is functional without downloading a model and uses OpenCV Telea inpainting locally. To use a model backend, install only the backend/runtime you trust, place its weights in this directory, and implement its local runner inside the existing adapter in `src/inpainting.py`. No supplied command uploads media or model inputs.
