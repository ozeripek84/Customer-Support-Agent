import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODELS = Path(os.getenv("MODELS_DIR", ROOT / "models"))

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:4b")
STAFF_TOKEN = os.getenv("STAFF_TOKEN", "demo-staff")

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
TOP_K = 5
MAX_REWRITES = 1  # the writer gets one second chance, then a person takes over
MAX_STEPS = 12  # LangGraph stops the run after this many nodes
LLM_TIMEOUT = 180  # seconds
