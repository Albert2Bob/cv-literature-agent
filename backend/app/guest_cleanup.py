"""清理过期访客及其会话；按行锁隔离多个服务进程。"""
import threading
from app.db import get_db
from app.logging_conf import get_logger

log = get_logger('guest_cleanup')
_started = False
_lock = threading.Lock()


def cleanup_expired_guests():
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM users WHERE is_guest=true AND guest_expires_at <= LOCALTIMESTAMP ORDER BY id LIMIT 100 FOR UPDATE SKIP LOCKED")
            ids = [row['id'] for row in cur.fetchall()]
            if not ids:
                return 0
            cur.execute("DELETE FROM chat_messages WHERE session_id IN (SELECT session_id FROM sessions WHERE user_id = ANY(%s))", (ids,))
            cur.execute("DELETE FROM chat_summaries WHERE session_id IN (SELECT session_id FROM sessions WHERE user_id = ANY(%s))", (ids,))
            cur.execute("DELETE FROM sessions WHERE user_id = ANY(%s)", (ids,))
            cur.execute("DELETE FROM users WHERE id = ANY(%s) AND is_guest=true AND guest_expires_at <= LOCALTIMESTAMP", (ids,))
        conn.commit()
        return len(ids)
    finally:
        conn.close()


def start_guest_cleanup(interval):
    global _started
    with _lock:
        if _started:
            return
        _started = True
    def worker():
        while True:
            try:
                while cleanup_expired_guests() == 100:
                    pass
            except Exception:
                log.exception('清理过期访客失败，将在下个周期重试')
            threading.Event().wait(interval)
    threading.Thread(target=worker, daemon=True, name='guest-cleanup').start()
