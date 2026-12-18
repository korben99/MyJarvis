"""Configuration du logging Jarvis et fabrique de loggers nommés.

Racine du paquet helpers : tous les autres sous-modules tirent `get_logger` d'ici.
"""

import logging
import os
from logging.handlers import RotatingFileHandler

_LOG_FORMAT = "%(asctime)s  %(name)-24s  %(levelname)s  %(message)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
_logging_configured = False


def setup_logging(log_file: str = "/opt/jarvis/logs/jarvis-api.log") -> None:
    """
    Configure the root Jarvis logger once: two rotating file handlers.
    - jarvis-api.log  : INFO+  (5 MB × 3, operational)
    - jarvis-debug.log: DEBUG+ (10 MB × 2, verbose — for review)
    Safe to call multiple times (no-op after first call).
    """
    global _logging_configured
    if _logging_configured:
        return
    _logging_configured = True

    fmt = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    log_dir = os.path.dirname(log_file)
    os.makedirs(log_dir, exist_ok=True)

    # INFO+ rotating file: 5 MB × 3 backups
    fh = RotatingFileHandler(
        log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    root.addHandler(fh)

    # DEBUG+ rotating file: 10 MB × 2 backups
    debug_file = os.path.join(log_dir, "jarvis-debug.log")
    dfh = RotatingFileHandler(
        debug_file, maxBytes=10 * 1024 * 1024, backupCount=2, encoding="utf-8"
    )
    dfh.setLevel(logging.DEBUG)
    dfh.setFormatter(fmt)
    root.addHandler(dfh)

    # Quiet noisy third-party loggers
    for noisy in (
        "httpx",
        "httpcore",
        "httpx2",
        "httpcore2",
        "primp",
        "sentence_transformers",
        "apscheduler",
        "urllib3",
        "asyncio",
        "rustls",
        "hyper_util",
        "h2",
        "reqwest",
        "hyper",
        "ddgs",
        "ddgs.ddgs",
        # Même pile Rust que `reqwest`/`hyper` ci-dessus, mais journalisée un cran plus
        # bas : `hickory_*` émet plusieurs lignes par résolution DNS et `hpack` une par
        # en-tête HTTP/2. À DEBUG, une poignée de recherches web suffit à reléguer les
        # lignes de Jarvis en minorité dans jarvis-debug.log — le fichier reste écrit,
        # mais il n'est plus lisible, donc plus consulté quand il faudrait.
        "hickory_net",
        "hickory_resolver",
        "cookie_store",
        "hpack",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Suppress known-spurious warnings that are harmless but noisy
    for suppress in (
        "ddgs.engines.yahoo_news",  # IndexError in post-processing — library catches it, results still returned
    ):
        logging.getLogger(suppress).setLevel(logging.ERROR)

    # yfinance journalise en ERROR des conditions que l'appelant traite : un 404 sur un
    # symbole inconnu et « possibly delisted » remontent au niveau ERROR alors que
    # `trading/market.py` les convertit en None et journalise déjà l'échec avec le ticker.
    # CRITICAL et non ERROR : c'est précisément le niveau ERROR qui est bruyant. Ces lignes
    # comptent dans `erreurs_log_24h`, qui alimente les vitals — donc un symbole invalide
    # dans un portefeuille lèverait un incident `degradation_interne` et ferait monter α,
    # pour une cause qui n'a rien d'une dégradation interne.
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)


def get_logger(name: str) -> logging.Logger:
    """Return a named Jarvis logger. Thin wrapper around logging.getLogger."""
    return logging.getLogger(name)
