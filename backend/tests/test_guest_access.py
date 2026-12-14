"""认证与访客隔离契约；外部 PostgreSQL / Redis 使用内存替身。"""
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from functools import wraps
from flask import Flask, jsonify, request

original = {k: v for k, v in sys.modules.items() if k == 'app' or k.startswith('app.')}
original_dependencies = {key: sys.modules.get(key) for key in ('psycopg', 'redis', 'redis.exceptions')}
for key in original: del sys.modules[key]
app_package = types.ModuleType('app'); app_package.__path__ = [str(Path(__file__).resolve().parents[1] / 'app')]; sys.modules['app'] = app_package
psycopg = types.ModuleType('psycopg'); sys.modules.setdefault('psycopg', psycopg)
redis = types.ModuleType('redis'); redis_exceptions = types.ModuleType('redis.exceptions')
class RedisError(Exception): pass
redis_exceptions.RedisError = RedisError
sys.modules.setdefault('redis', redis); sys.modules.setdefault('redis.exceptions', redis_exceptions)
db = types.ModuleType('app.db'); db.get_db = lambda: None; sys.modules['app.db'] = db
logging = types.ModuleType('app.logging_conf')
class Logger:
    def __getattr__(self, name): return lambda *args, **kwargs: None
logging.get_logger = lambda name: Logger(); logging.update_request_context = lambda **kwargs: None; sys.modules['app.logging_conf'] = logging
store = types.ModuleType('app.redis_store'); tokens = {}; counters = {}
store.save_session = lambda jti, uid, ttl: tokens.update({jti: uid})
store.session_is_active = lambda jti, uid: tokens.get(jti) == uid
store.revoke_session = lambda jti: tokens.pop(jti, None) is not None
store.allow_guest_creation = lambda address, limit: True
def consume(uid, ttl, limit):
    counters[uid] = counters.get(uid, 0) + 1
    return counters[uid] <= limit
store.consume_guest_request = consume
sys.modules['app.redis_store'] = store
history = types.ModuleType('app.chat_history')
history.get_user_session = lambda uid, sid: {'session_id': sid} if sid == f'owned-{uid}' else None
history.CHAT_TYPE_AGENT = 'agent'; history.CHAT_TYPE_DOC = 'doc'; history.VALID_CHAT_TYPES = ('doc', 'agent', 'tool_calling', 'code')
history.create_session = lambda *args: 'new'; history.delete_session = lambda *args: None
history.get_session_messages = lambda *args: []; history.get_user_sessions = lambda *args: []
history.rename_session = lambda *args: None; history.validate_session_selection = lambda *args: None
history.load_summary = lambda *args: 'private'
sys.modules['app.chat_history'] = history
from app import auth
from app.routes import session
from app import guest_cleanup
for key in list(sys.modules):
    if key == 'app' or key.startswith('app.'): del sys.modules[key]
sys.modules.update(original)
for key, module in original_dependencies.items():
    if module is None: sys.modules.pop(key, None)
    else: sys.modules[key] = module


class Cursor:
    def __init__(self, uid): self.uid = uid
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def execute(self, *args): pass
    def fetchone(self): return {'id': self.uid}
class Connection:
    def __init__(self, uid): self.uid = uid
    def cursor(self): return Cursor(self.uid)
    def commit(self): pass
    def close(self): pass


class GuestAccessTests(unittest.TestCase):
    def setUp(self):
        tokens.clear(); counters.clear()
        self.app = Flask(__name__); self.app.config.update(JWT_SECRET='test-secret-with-at-least-32-bytes', GUEST_EXPIRE_HOURS=24, GUEST_MAX_REQUESTS=1)
        self.app.register_blueprint(auth.auth_bp); self.app.register_blueprint(session.session_bp)
        @self.app.route('/protected')
        @auth.login_required
        @auth.regular_user_required
        def protected(): return jsonify({'code': 0})
        @self.app.route('/chat-check/<sid>')
        @auth.login_required
        def chat_check(sid): return auth.authorize_chat(sid) or jsonify({'code': 0})
        self.client = self.app.test_client()
        self.patcher = patch.dict(sys.modules, {'app.redis_store': store, 'app.chat_history': history, 'app.logging_conf': logging})
        self.patcher.start(); self.addCleanup(self.patcher.stop)

    def test_distinct_guests_expire_and_cannot_use_regular_resources(self):
        with patch.object(auth, 'get_db', side_effect=[Connection(1), Connection(2)]):
            first = self.client.post('/api/auth/guest').get_json()['data']
            second = self.client.post('/api/auth/guest').get_json()['data']
        self.assertNotEqual(first['user_id'], second['user_id'])
        self.assertEqual(first['expires_in'], 86400)
        h1 = {'Authorization': 'Bearer ' + first['token']}; h2 = {'Authorization': 'Bearer ' + second['token']}
        self.assertEqual(self.client.get('/protected', headers=h1).status_code, 403)
        self.assertEqual(self.client.get('/api/auth/verify', headers=h1).get_json()['data']['user_type'], 'guest')
        self.assertEqual(self.client.get('/api/session/owned-1/messages', headers=h2).status_code, 404)
        self.assertEqual(self.client.get('/chat-check/owned-1', headers=h1).status_code, 200)
        self.assertEqual(self.client.get('/chat-check/owned-1', headers=h1).status_code, 429)
        self.assertEqual(self.client.post('/api/auth/logout', headers=h1).status_code, 200)
        self.assertEqual(self.client.get('/api/auth/verify', headers=h1).status_code, 401)
        self.assertEqual(self.client.get('/api/auth/verify', headers=h2).status_code, 200)

    def test_unauthenticated_and_guest_code_rejected(self):
        self.assertEqual(self.client.get('/api/session/list').status_code, 401)
        with patch.object(auth, 'get_db', return_value=Connection(3)):
            guest = self.client.post('/api/auth/guest').get_json()['data']
        response = self.client.post('/api/session/create', json={'chat_type': 'code'}, headers={'Authorization': 'Bearer ' + guest['token']})
        self.assertEqual(response.status_code, 403)

    def test_expired_jwt_is_rejected_even_if_redis_entry_exists(self):
        with self.app.app_context():
            token = auth.make_token(11, 'guest_test', 'guest', -1)
        self.assertEqual(self.client.get('/api/auth/verify', headers={'Authorization': 'Bearer ' + token}).status_code, 401)

    def test_cross_user_operations_are_rejected_before_mutation(self):
        with patch.object(auth, 'get_db', return_value=Connection(7)):
            guest = self.client.post('/api/auth/guest').get_json()['data']
        headers = {'Authorization': 'Bearer ' + guest['token']}
        with patch.object(session, 'delete_session') as delete, patch.object(session, 'rename_session') as rename, patch.object(session, 'get_session_messages') as messages:
            self.assertEqual(self.client.get('/api/session/owned-8').status_code, 401)
            self.assertEqual(self.client.get('/api/session/owned-8', headers=headers).status_code, 404)
            self.assertEqual(self.client.get('/api/session/owned-8/messages', headers=headers).status_code, 404)
            self.assertEqual(self.client.get('/api/session/owned-8/summary', headers=headers).status_code, 404)
            self.assertEqual(self.client.put('/api/session/rename', json={'session_id': 'owned-8', 'title': 'x'}, headers=headers).status_code, 404)
            self.assertEqual(self.client.delete('/api/session/owned-8', headers=headers).status_code, 404)
            delete.assert_not_called(); rename.assert_not_called(); messages.assert_not_called()

    def test_cleanup_selects_expired_guest_ids_and_scopes_deletions(self):
        class CleanupCursor:
            def __init__(self): self.queries = []
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def execute(self, sql, args=None): self.queries.append((sql, args))
            def fetchall(self): return [{'id': 22}]
        class CleanupConnection:
            def __init__(self): self.cur = CleanupCursor(); self.committed = False
            def cursor(self): return self.cur
            def commit(self): self.committed = True
            def close(self): pass
        conn = CleanupConnection()
        with patch.object(guest_cleanup, 'get_db', return_value=conn):
            self.assertEqual(guest_cleanup.cleanup_expired_guests(), 1)
        self.assertIn('is_guest=true AND guest_expires_at <= LOCALTIMESTAMP', conn.cur.queries[0][0])
        for _, args in conn.cur.queries[1:]: self.assertEqual(args, ([22],))
        self.assertTrue(conn.committed)


if __name__ == '__main__': unittest.main()
