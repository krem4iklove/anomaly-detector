import sqlite3
from datetime import datetime

DB_PATH = "/home/krem/Desktop/anomaly_detector/logs/anomalies.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS anomalies (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        institution_id TEXT,
        anomaly_type TEXT,
        n_flows REAL,
        n_bytes REAL,
        avg_duration REAL,
        dir_ratio REAL,
        n_dest_ports REAL,
        score REAL,
        details TEXT
    )''')
    conn.commit()
    conn.close()

def save_anomaly(institution_id, anomaly_type, row, score):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''INSERT INTO anomalies 
        (timestamp, institution_id, anomaly_type, n_flows, n_bytes, 
         avg_duration, dir_ratio, n_dest_ports, score, details)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
         institution_id, anomaly_type,
         row.get('n_flows', 0), row.get('n_bytes', 0),
         row.get('avg_duration', 0), row.get('dir_ratio_packets', 0),
         row.get('sum_n_dest_ports', 0), score,
         str(dict(row))))
    conn.commit()
    conn.close()

def get_last_anomalies(limit=10):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''SELECT timestamp, institution_id, anomaly_type, 
                 n_flows, n_bytes, score 
                 FROM anomalies 
                 ORDER BY id DESC LIMIT ?''', (limit,))
    rows = c.fetchall()
    conn.close()
    return rows

def get_stats():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT COUNT(*) FROM anomalies')
    total = c.fetchone()[0]
    c.execute('''SELECT anomaly_type, COUNT(*) 
                 FROM anomalies 
                 GROUP BY anomaly_type''')
    by_type = c.fetchall()
    c.execute('''SELECT COUNT(*) FROM anomalies 
                 WHERE timestamp >= date("now")''')
    today = c.fetchone()[0]
    conn.close()
    return total, by_type, today

init_db()
