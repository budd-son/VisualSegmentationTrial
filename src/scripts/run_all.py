"""Compatibility entry point.

The canonical implementation lives in src.main. Keeping a second copy of the
pipeline here caused configuration and shot-cache formats to drift.
"""
from src.main import main


if __name__ == "__main__":
    main()
