"""Application entry point."""

from config import settings
from ui.app import build_interface

if __name__ == "__main__":
    app = build_interface()
    app.launch(server_name=settings.gradio_host, server_port=settings.gradio_port)
