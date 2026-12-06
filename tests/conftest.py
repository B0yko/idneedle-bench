"""The standard test suite may not contact a model host (or any other service)."""

import socket

import pytest


@pytest.fixture(autouse=True)
def no_outbound_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    def reject(*args: object, **kwargs: object) -> None:
        pytest.fail("outbound network attempted during an offline benchmark test")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket.socket, "connect_ex", reject)
    monkeypatch.setattr(socket, "getaddrinfo", reject)
