import os
import pytest

from banc_test.safety import validate_collection, validate_glpi_url


def test_collection_rejects_production():
    with pytest.raises(PermissionError):
        validate_collection("tickets_resolus")


def test_collection_rejects_non_prefixed():
    with pytest.raises(PermissionError):
        validate_collection("other")


def test_collection_accepts_test_prefix():
    validate_collection("test_run_scenario")


def test_external_glpi_rejected(monkeypatch):
    monkeypatch.setenv("TEST_ALLOWED_HOSTS", "localhost,127.0.0.1")
    with pytest.raises(PermissionError):
        validate_glpi_url("https://glpi.example.test/apirest.php")


def test_external_glpi_verbeux_override(monkeypatch):
    monkeypatch.setenv("TEST_ALLOWED_HOSTS", "localhost,127.0.0.1")
    validate_glpi_url("https://glpi.example.test/apirest.php", verbose_override=True)
