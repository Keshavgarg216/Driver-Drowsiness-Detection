# logger.py
import logging
import sqlite3
from datetime import datetime
from config import LOG_FILE_PATH, DB_PATH

# ── Text Logger ──────────────────────────────────────────
logging.basicConfig(
    filename=LOG_FILE_PATH,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("DrowsinessLogger")

def log_event(ear, mar, pitch, alert_level, session_id):
    """Log a drowsiness event to both text log and SQLite DB."""
    msg = f"EAR={ear:.3f} MAR={mar:.3f} PITCH={pitch:.1f} ALERT={alert_level}"
    logger.info(msg)
    _db_insert(ear, mar, pitch, alert_level, session_id)

# ── SQLite DB ────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp  TEXT,
            ear        REAL,
            mar        REAL,
            pitch      REAL,
            alert      TEXT,
            session_id TEXT
        )
    """)
    conn.commit()
    conn.close()

def _db_insert(ear, mar, pitch, alert_level, session_id):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO events VALUES (NULL,?,?,?,?,?,?)",
        (datetime.now().isoformat(), ear, mar, pitch, alert_level, session_id)
    )
    conn.commit()
    conn.close()