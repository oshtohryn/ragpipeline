from ragpipeline.utils import slugify, book_dir


def test_slugify():
    assert slugify("RF Circuit Design (2nd ed)!") == "rf-circuit-design-2nd-ed"


def test_book_dir_creates_dirs(tmp_path):
    d = book_dir(tmp_path, "RF Circuit Design")
    assert d.exists()
    assert (d / "stages").is_dir()
    assert (d / "figures").is_dir()
    assert d.name == "rf-circuit-design"
