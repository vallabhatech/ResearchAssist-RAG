"""Password migration and signing key regression tests."""
import hashlib
from unittest.mock import Mock

import pytest

from src.api.jwt_auth import create_access_token, verify_token
from src.api.user_manager import UserManager


def test_password_hashes_are_salted_and_verify():
    manager = object.__new__(UserManager)
    first = manager._hash_password('correct horse')
    second = manager._hash_password('correct horse')
    assert first != second
    assert manager._verify_password('correct horse', first)
    assert not manager._verify_password('incorrect', first)
    assert not manager._verify_password('correct horse', 'pbkdf2_sha256$oops')


def test_legacy_login_migrates_only_on_success():
    manager = object.__new__(UserManager)
    manager.client = Mock()
    manager.collection_name = 'users'
    manager.get_user_by_username = Mock(return_value={
        'user_id': 'u1', 'username': 'user', 'email': 'u@example.test',
        'password_hash': hashlib.sha256(b'secret').hexdigest(),
    })
    assert manager.authenticate_user('user', 'wrong') is None
    manager.client.set_payload.assert_not_called()
    assert manager.authenticate_user('user', 'secret')['user_id'] == 'u1'
    hashed = manager.client.set_payload.call_args.kwargs['payload']['password_hash']
    assert hashed.startswith('pbkdf2_sha256$')
    assert manager._verify_password('secret', hashed)


def test_jwt_requires_secret_and_round_trips(monkeypatch):
    monkeypatch.delenv('JWT_SECRET_KEY', raising=False)
    with pytest.raises(RuntimeError):
        create_access_token('u', 'name')
    monkeypatch.setenv('JWT_SECRET_KEY', 'x' * 40)
    token = create_access_token('u', 'name')
    assert verify_token(token)['user_id'] == 'u'
    assert verify_token(token + 'x') is None
