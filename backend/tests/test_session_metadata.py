"""会话元数据契约测试，不连接真实数据库或修改现有数据。"""
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from flask import Flask, request

# 只隔离本测试所需的数据库和认证依赖，不启动完整应用和外部服务。
original_app_modules = {key: value for key, value in sys.modules.items() if key == 'app' or key.startswith('app.')}
for key in original_app_modules:
    del sys.modules[key]
package = types.ModuleType("app")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "app")]
sys.modules["app"] = package
db = types.ModuleType("app.db")
db.get_db = lambda: None
db.ensure_updated_at_function = lambda cur: None
db.ensure_updated_at_trigger = lambda cur, *args: None
sys.modules["app.db"] = db
logging = types.ModuleType("app.logging_conf")
class Logger:
    def __getattr__(self, name):
        return lambda *args, **kwargs: None
logging.get_logger = lambda name: Logger()
logging.shorten = lambda value, *args: value
sys.modules["app.logging_conf"] = logging
auth = types.ModuleType("app.auth")
def login_required(fn):
    from functools import wraps
    @wraps(fn)
    def wrapped(*args, **kwargs):
        request.current_user = {"user_id": 1}
        return fn(*args, **kwargs)
    return wrapped
auth.login_required = login_required
auth.is_guest = lambda: False
sys.modules["app.auth"] = auth

from app import chat_history
from app.routes import session as routes

for key in list(sys.modules):
    if key == 'app' or key.startswith('app.'):
        del sys.modules[key]
sys.modules.update(original_app_modules)


class RecordingCursor:
    def __init__(self): self.statements = []
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def execute(self, query, args=None): self.statements.append((query, args))
    def fetchone(self): return None


class RecordingConnection:
    def __init__(self): self.cur = RecordingCursor(); self.committed = False
    def cursor(self): return self.cur
    def commit(self): self.committed = True
    def close(self): pass


class SessionMetadataTests(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__)
        app.register_blueprint(routes.session_bp)
        self.client = app.test_client()

    def test_schema_migration_is_additive_and_does_not_backfill(self):
        conn = RecordingConnection()
        with patch.object(chat_history, "get_db", return_value=conn):
            chat_history.init_tables()
        sql = "\n".join(query for query, _ in conn.cur.statements)
        self.assertIn("ADD COLUMN IF NOT EXISTS task_mode", sql)
        self.assertIn("ADD COLUMN IF NOT EXISTS engine", sql)
        self.assertNotIn("UPDATE sessions SET task_mode", sql)
        self.assertTrue(conn.committed)

    def test_creation_validates_combinations_and_supports_legacy_client(self):
        cases = [("doc", "paper", "chain"), ("doc", "research", "chain"),
                 ("agent", "research", "react"), ("tool_calling", "research", "tool_calling"),
                 ("code", "research", "code")]
        with patch.object(routes, "create_session", return_value="s1") as create:
            for chat_type, mode, engine in cases:
                res = self.client.post('/api/session/create', json={"chat_type": chat_type, "task_mode": mode, "engine": engine})
                self.assertEqual(res.status_code, 201)
                self.assertEqual(create.call_args.args[3:], (mode, engine))
            legacy = self.client.post('/api/session/create', json={"chat_type": "doc"})
            self.assertEqual(legacy.status_code, 201)
            self.assertEqual(create.call_args.args[3:], (None, None))
            for payload in [{"chat_type": "doc", "task_mode": "paper", "engine": "code"},
                            {"chat_type": "agent", "task_mode": "paper", "engine": "chain"},
                            {"chat_type": "doc", "task_mode": "paper"}]:
                self.assertEqual(self.client.post('/api/session/create', json=payload).status_code, 400)

    def test_insert_persists_metadata_and_legacy_nulls(self):
        for mode, engine in [("research", "chain"), (None, None)]:
            conn = RecordingConnection()
            with patch.object(chat_history, "get_db", return_value=conn):
                chat_history.create_session(1, "doc", "title", mode, engine)
            sql, values = conn.cur.statements[0]
            self.assertIn("task_mode, engine", sql)
            self.assertEqual(values[-2:], (mode, engine))
            self.assertTrue(conn.committed)

    def test_detail_query_scopes_session_by_user(self):
        conn = RecordingConnection()
        with patch.object(chat_history, "get_db", return_value=conn):
            chat_history.get_user_session(123, 's1')
        sql, values = conn.cur.statements[0]
        self.assertIn('user_id=%s AND session_id=%s', sql)
        self.assertEqual(values, (123, 's1'))

    def test_list_and_detail_return_metadata_and_scope_detail_to_user(self):
        row = {"session_id": "s1", "title": "t", "chat_type": "doc", "task_mode": "research", "engine": "chain", "created_at": None, "updated_at": None}
        with patch.object(routes, "get_user_sessions", return_value=[row]), patch.object(routes, "get_user_session", return_value=row) as get:
            item = self.client.get('/api/session/list?chat_type=doc').get_json()["data"][0]
            self.assertEqual((item["task_mode"], item["engine"]), ("research", "chain"))
            detail = self.client.get('/api/session/s1').get_json()["data"]
            self.assertEqual(detail, item)
            get.assert_called_once_with(1, "s1")
        with patch.object(routes, "get_user_session", return_value=None):
            self.assertEqual(self.client.get('/api/session/other').status_code, 404)
        legacy = routes._session_data({**row, "task_mode": None, "engine": None})
        self.assertIsNone(legacy["task_mode"])
        self.assertIsNone(legacy["engine"])


if __name__ == '__main__': unittest.main()
