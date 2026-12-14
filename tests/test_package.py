from importlib.metadata import version

import drawiq


def test_package_import():
    assert drawiq.__name__ == "drawiq"


def test_package_version():
    assert version("drawiq") == "0.1.0"
