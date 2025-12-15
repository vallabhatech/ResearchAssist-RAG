"""Entry point for Hugging Face Spaces."""
import os
import uvicorn
from src.api.main import app

if __name__ == "__main__":
    port = int(os.getenv("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)

