"""
logging_config.py — Structured logging configuration

Sets up:
  - Console handler (INFO level)
  - File handler (DEBUG level — full trace in logs/)
  - Consistent format with timestamp, level, module, message
"""

import logging
import logging.handlers
import os
from config import LOG_DIR, LOG_LEVEL

def setup_logging():
    os.makedirs(LOG_DIR, exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)-35s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # Console — INFO and above
    ch = logging.StreamHandler()
    ch.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    ch.setFormatter(fmt)
    root.addHandler(ch)

    # Rotating file — DEBUG (full trace)
    fh = logging.handlers.RotatingFileHandler(
        os.path.join(LOG_DIR, "hiring_engine.log"),
        maxBytes=10 * 1024 * 1024,   # 10 MB
        backupCount=5,
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(fh)

    # Silence noisy third-party loggers
    for noisy in ["httpx", "httpcore", "langgraph", "langchain"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logging.getLogger(__name__).info("Logging initialised")
