"""Ensure no person-level crash fields are loaded or written (CLAUDE.md §5.1)."""
import pytest

pytestmark = pytest.mark.skip(reason="crash loader not implemented yet")


def test_loader_only_returns_whitelisted_columns(): ...
