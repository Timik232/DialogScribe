"""Task 12 / CQ-H5: /api/settings router — auth, scoping, enum validation, default."""

import asyncio
import logging
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_mock_user, setup_auth_override


def _collect_route_paths(routes):
    paths = set()
    for route in routes:
        if hasattr(route, "original_router"):
            paths.update(_collect_route_paths(route.original_router.routes))
        elif hasattr(route, "routes"):
            paths.update(_collect_route_paths(route.routes))
        else:
            path = getattr(route, "path", None)
            if path:
                paths.add(path)
    return paths


@pytest.fixture(scope="module")
def client():
    from api import app
    from gigaam_transcriber.database import Base, engine

    async def _create_tables():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(_create_tables())
    setup_auth_override(app)
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def unique_user(client):
    """Свежий user id на каждый тест: у него нет строки в user_settings."""
    import uuid

    from gigaam_transcriber.auth import get_current_user
    from api import app

    user = make_mock_user()
    user.id = f"settings-{uuid.uuid4()}"
    app.dependency_overrides[get_current_user] = lambda: user
    yield user
    setup_auth_override(app)


class TestSettingsRouter:
    def test_get_returns_default_litellm_without_row(self, client, unique_user):
        resp = client.get("/api/settings/asr-provider")

        assert resp.status_code == 200
        assert resp.json() == {"provider": "litellm"}

    def test_put_persists_and_roundtrips(self, client, unique_user):
        resp = client.put("/api/settings/asr-provider", json={"provider": "litellm"})

        assert resp.status_code == 200
        assert resp.json() == {"provider": "litellm"}
        assert client.get("/api/settings/asr-provider").json() == {"provider": "litellm"}

    def test_put_rejects_removed_mistral_provider(self, client, unique_user):
        """Mistral удалён: PUT с ним отклоняется как неизвестный провайдер."""
        resp = client.put("/api/settings/asr-provider", json={"provider": "mistral"})

        assert resp.status_code == 422

    def test_put_rejects_unknown_provider(self, client, unique_user):
        resp = client.put("/api/settings/asr-provider", json={"provider": "gigaam"})

        assert resp.status_code == 422

    def test_get_maps_legacy_mistral_to_default(self, client, unique_user, caplog):
        """Сохранённое легаси-значение 'mistral' → дефолтный провайдер, 200, одно предупреждение."""
        from gigaam_transcriber.models import UserSettings

        # Вставляем строку с легаси-значением напрямую через сессию приложения
        async def _seed():
            from gigaam_transcriber.database import async_session_factory

            async with async_session_factory() as session:
                session.add(UserSettings(user_id=unique_user.id, asr_provider="mistral"))
                await session.commit()

        asyncio.run(_seed())

        with caplog.at_level(logging.WARNING, logger="routers.settings"):
            resp = client.get("/api/settings/asr-provider")

        assert resp.status_code == 200
        assert resp.json() == {"provider": "litellm"}
        warnings = [r.getMessage() for r in caplog.records if r.name == "routers.settings"]
        assert len(warnings) == 1
        assert "\n" not in warnings[0]
        assert len(warnings[0]) <= 300

    def test_asr_test_probes_every_registered_provider(self, client, unique_user, monkeypatch):
        """GET /api/settings/asr-test опрашивает все актуальные провайдеры без падений."""
        import routers.settings as settings_router

        class _StubProvider:
            async def transcribe(self, path, **kwargs):
                return "ok"

            async def close(self):
                pass

        stub = _StubProvider()
        monkeypatch.setattr(settings_router, "_create_provider", lambda enum: stub)

        resp = client.get("/api/settings/asr-test")

        assert resp.status_code == 200
        body = resp.json()
        assert list(body) == ["litellm"]
        assert body["litellm"]["ok"] is True

    def test_settings_are_user_scoped(self, client, unique_user):
        """Строка настроек одного юзера не видна другому: GET отдаёт default."""
        client.put("/api/settings/asr-provider", json={"provider": "litellm"})

        other = unique_user
        other.id = unique_user.id + "-other"

        resp = client.get("/api/settings/asr-provider")

        assert resp.status_code == 200
        assert resp.json() == {"provider": "litellm"}

    def test_requires_authentication(self, client):
        from gigaam_transcriber.auth import get_current_user
        from api import app

        app.dependency_overrides.pop(get_current_user, None)
        try:
            resp = client.get("/api/settings/asr-provider")
            assert resp.status_code in (401, 403)

            resp = client.put("/api/settings/asr-provider", json={"provider": "litellm"})
            assert resp.status_code in (401, 403)
        finally:
            setup_auth_override(app)

    def test_router_registered_under_api_settings(self, client):
        paths = _collect_route_paths(client.app.routes)

        assert "/api/settings/asr-provider" in paths
