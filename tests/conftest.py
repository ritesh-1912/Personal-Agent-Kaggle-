"""Load local credentials for explicitly selected live tests only."""
import os
from pathlib import Path

import pytest
from dotenv import load_dotenv


@pytest.fixture(autouse=True)
def live_credentials(request):
    if request.node.get_closest_marker("live_eval"):
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            pytest.skip("Live Gemini tests need GOOGLE_API_KEY or GEMINI_API_KEY")
