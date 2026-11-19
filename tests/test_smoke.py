from importlib.metadata import version

import hermes


def test_version_matches_package_metadata() -> None:
    assert hermes.__version__ == version("hermes")
