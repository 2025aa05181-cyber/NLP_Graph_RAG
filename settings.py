"""Load configuration relative to the source directory on every operating system."""

from pathlib import Path
import os

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
DATA_DIR = ROOT / os.getenv("RAG_DATA_DIR", "instance")
CORPUS = ("nursery-alice-chapter-ix.pdf", "looking-glass-chess.png", "wonderland.pdf", "looking-glass.txt")
