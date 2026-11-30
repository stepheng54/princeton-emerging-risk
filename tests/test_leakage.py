"""Leakage tests (CLAUDE.md §6, §11 step 2). These must pass before any result is reported."""
import pytest

pytestmark = pytest.mark.skip(reason="split code not implemented yet")


def test_no_princeton_nodes_in_training_graph(): ...


def test_buffer_ring_excluded_from_training(): ...


def test_no_post_2015_crashes_in_training_labels(): ...


def test_scalers_and_imputers_fit_on_training_only(): ...


def test_crash_history_not_in_feature_matrix(): ...
