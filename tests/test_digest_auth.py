"""HTTP Digest authentication (``auth_type: digest``).

A Trac behind e.g. Apache ``mod_auth_digest`` refuses Basic credentials,
so ``TRAC_AUTH_TYPE=digest`` (YAML ``trac.auth_type``) makes every
``TracClient`` session, and the capability scraper, answer the server's
Digest challenge instead.

Like ``test_session_destination_scope.py``, these run against real
``http.server`` listeners on 127.0.0.1, not mocks: what matters is what
``requests`` puts on the wire. The ``own`` listener enforces RFC 7616
Digest (MD5, ``qop=auth``) and checks every response it receives against
the password, so a passing RPC really authenticated.

The origin tests pin the one place Digest differs from Basic under
ticket #118: ``requests.auth.HTTPDigestAuth`` resends the challenged
request through the transport adapter, around ``ScopedSession.send``'s
header stripping. A foreign origin that challenges must still never
receive a Digest response computed from the caller's password.
"""

import hashlib
import os
import re
import threading
import xmlrpc.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from trac_mcp_server.config import (
    AuthType,
    Config,
    load_config,
    validate_config,
)
from trac_mcp_server.config_schema import (
    TracConfig,
    UnifiedConfig,
    to_legacy_config,
)
from trac_mcp_server.core.client import TracClient
from trac_mcp_server.core.scope import ScopedDigestAuth, session_auth
from trac_mcp_server.detection.web_scraper import scrape_about_page

USERNAME = "agent_rpc"
PASSWORD = "s3cret-pw"
REALM = "trac"

ABOUT_PAGE = b"<html><body><h1>Trac 1.6</h1></body></html>"


def _md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def _parse_digest(header: str) -> dict[str, str]:
    return {
        k: v1 or v2
        for k, v1, v2 in re.findall(
            r'(\w+)=(?:"([^"]*)"|([^\s,]*))', header[len("Digest ") :]
        )
    }


class _DigestListener:
    """A real HTTP listener that demands Digest auth on every path.

    Records ``(method, path, Authorization)`` for every request. A
    request with a valid Digest response for USERNAME/PASSWORD gets 200
    (an XML-RPC response for POST, an about page for GET); anything else
    gets 401 with a fresh challenge. ``redirect_to`` makes every request
    answer 302 to that URL instead, before any auth check.
    """

    def __init__(self):
        self.requests: list[tuple[str, str, str | None]] = []
        self.verified = 0
        self.redirect_to: str | None = None
        listener = self

        class Handler(BaseHTTPRequestHandler):
            def _valid(self, auth: str | None) -> bool:
                if not auth or not auth.startswith("Digest "):
                    return False
                p = _parse_digest(auth)
                if p.get("username") != USERNAME:
                    return False
                ha1 = _md5(f"{USERNAME}:{REALM}:{PASSWORD}")
                ha2 = _md5(f"{self.command}:{p.get('uri')}")
                expected = _md5(
                    f"{ha1}:{p.get('nonce')}:{p.get('nc')}:"
                    f"{p.get('cnonce')}:{p.get('qop')}:{ha2}"
                )
                return p.get("response") == expected

            def _answer(self):
                auth = self.headers.get("Authorization")
                listener.requests.append(
                    (self.command, self.path, auth)
                )
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                if listener.redirect_to is not None:
                    self.send_response(302)
                    self.send_header("Location", listener.redirect_to)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if not self._valid(auth):
                    nonce = os.urandom(8).hex()
                    self.send_response(401)
                    self.send_header(
                        "WWW-Authenticate",
                        f'Digest realm="{REALM}", nonce="{nonce}", '
                        'qop="auth", algorithm=MD5',
                    )
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                listener.verified += 1
                if self.command == "POST":
                    body = xmlrpc.client.dumps(
                        ("1.2.0",), methodresponse=True
                    ).encode()
                    ctype = "text/xml"
                else:
                    body, ctype = ABOUT_PAGE, "text/html"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = _answer
            do_POST = _answer

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self._thread.start()

    def auths(self) -> list[str | None]:
        return [auth for _, _, auth in self.requests]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def own():
    listener = _DigestListener()
    yield listener
    listener.close()


@pytest.fixture
def foreign():
    listener = _DigestListener()
    yield listener
    listener.close()


def _config(base: str, auth_type: AuthType = "digest") -> Config:
    return Config(
        trac_url=f"{base}/trac_test",
        username=USERNAME,
        password=PASSWORD,
        auth_type=auth_type,
    )


# ---------------------------------------------------------------------------
# Talking to a Digest-protected Trac
# ---------------------------------------------------------------------------


class TestDigestRpc:
    def test_rpc_authenticates_with_digest(self, own):
        client = TracClient(_config(own.base))
        assert client.validate_connection() == "1.2.0"
        assert own.verified == 1
        # Never a Basic header, which would put the password on the wire.
        assert not any(a and a.startswith("Basic") for a in own.auths())

    def test_nonce_is_reused_after_first_challenge(self, own):
        client = TracClient(_config(own.base))
        client.validate_connection()
        client.validate_connection()
        # 401 + signed retry, then one preemptively signed request.
        assert own.verified == 2
        assert len(own.requests) == 3

    def test_basic_config_cannot_reach_digest_trac(self, own):
        client = TracClient(_config(own.base, "basic"))
        with pytest.raises(requests.HTTPError) as exc:
            client.validate_connection()
        assert exc.value.response.status_code == 401
        assert own.verified == 0

    def test_about_page_scrape_uses_digest(self, own):
        config = _config(own.base)
        auth = session_auth(config, config.trac_url)
        result = scrape_about_page(config.trac_url, auth)
        assert result["trac_version"] == "1.6"
        assert own.verified == 1


class TestSessionAuth:
    def test_basic_is_the_default_tuple(self, own):
        config = Config(
            trac_url=f"{own.base}/trac_test",
            username=USERNAME,
            password=PASSWORD,
        )
        assert config.auth_type == "basic"
        assert TracClient(config).session.auth == (USERNAME, PASSWORD)

    def test_digest_session_auth_is_scoped(self, own):
        auth = TracClient(_config(own.base)).session.auth
        assert isinstance(auth, ScopedDigestAuth)
        assert auth.own_url == f"{own.base}/trac_test"


# ---------------------------------------------------------------------------
# Ticket #118 under Digest: credentials stay on the client's own origin
# ---------------------------------------------------------------------------


class TestDigestOrigin:
    def test_foreign_challenge_is_not_answered(self, own, foreign):
        session = TracClient(_config(own.base)).session
        response = session.get(f"{foreign.base}/trac_test/wiki")
        assert response.status_code == 401
        # One anonymous request; the challenge got no signed retry.
        assert foreign.auths() == [None]

    def test_foreign_challenge_after_own_nonce_is_not_answered(
        self, own, foreign
    ):
        client = TracClient(_config(own.base))
        client.validate_connection()  # caches own's nonce
        response = client.session.get(f"{foreign.base}/trac_test/wiki")
        assert response.status_code == 401
        assert foreign.auths() == [None]

    def test_redirect_to_foreign_challenge_is_not_answered(
        self, own, foreign
    ):
        client = TracClient(_config(own.base))
        client.validate_connection()
        own.redirect_to = f"{foreign.base}/trac_test/wiki"
        response = client.session.get(f"{own.base}/trac_test/wiki")
        assert response.status_code == 401
        assert foreign.auths() == [None]

    def test_scoped_digest_auth_alone_skips_foreign(self, foreign):
        # Without ScopedSession's stripping: the auth object itself
        # refuses, since its 401 retry never goes back through send().
        auth = ScopedDigestAuth(
            USERNAME, PASSWORD, "http://127.0.0.1:1/"
        )
        with requests.Session() as s:
            response = s.get(f"{foreign.base}/x", auth=auth)
        assert response.status_code == 401
        assert foreign.auths() == [None]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@pytest.fixture
def base_env(monkeypatch):
    monkeypatch.setenv("TRAC_URL", "https://trac.example.com")
    monkeypatch.setenv("TRAC_USERNAME", "user")
    monkeypatch.setenv("TRAC_PASSWORD", "pass")
    monkeypatch.delenv("TRAC_AUTH_TYPE", raising=False)
    return monkeypatch


class TestAuthTypeConfig:
    def test_default_is_basic(self, base_env):
        assert load_config().auth_type == "basic"

    @pytest.mark.parametrize("value", ["digest", "DIGEST", " Digest "])
    def test_env_digest(self, base_env, value):
        base_env.setenv("TRAC_AUTH_TYPE", value)
        assert load_config().auth_type == "digest"

    def test_env_invalid_refused(self, base_env):
        base_env.setenv("TRAC_AUTH_TYPE", "ntlm")
        with pytest.raises(ValueError, match="TRAC_AUTH_TYPE"):
            load_config()

    def test_yaml_fallback(self, base_env):
        config = load_config(yaml_fallbacks={"auth_type": "digest"})
        assert config.auth_type == "digest"

    def test_env_overrides_yaml(self, base_env):
        base_env.setenv("TRAC_AUTH_TYPE", "basic")
        config = load_config(yaml_fallbacks={"auth_type": "digest"})
        assert config.auth_type == "basic"

    def test_validate_config_refuses_unknown(self):
        config = Config(
            trac_url="https://trac.example.com",
            username="u",
            password="p",
            auth_type="ntlm",  # type: ignore[arg-type]
        )
        with pytest.raises(ValueError, match="auth type"):
            validate_config(config)

    def test_schema_accepts_any_case(self):
        assert TracConfig(auth_type="Digest").auth_type == "digest"

    def test_schema_refuses_unknown(self):
        with pytest.raises(ValueError):
            TracConfig(auth_type="ntlm")

    def test_legacy_config_carries_it(self):
        unified = UnifiedConfig(trac=TracConfig(auth_type="digest"))
        assert to_legacy_config(unified).auth_type == "digest"
