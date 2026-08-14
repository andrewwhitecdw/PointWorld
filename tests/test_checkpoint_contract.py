# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from pointworld.checkpoint_contract import _normalize_domains


def test_normalize_domains_accepts_valid_list():
    assert _normalize_domains(["a", "b"], "ctx") == ["a", "b"]


def test_normalize_domains_accepts_valid_tuple():
    assert _normalize_domains(("a", "b"), "ctx") == ["a", "b"]


def test_normalize_domains_rejects_none_in_list():
    with pytest.raises(RuntimeError, match="ctx must not contain None entries"):
        _normalize_domains(["a", None, "b"], "ctx")


def test_normalize_domains_rejects_none_in_tuple():
    with pytest.raises(RuntimeError, match="ctx must not contain None entries"):
        _normalize_domains(("a", None), "ctx")

