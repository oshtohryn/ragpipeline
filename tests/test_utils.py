from ragpipeline.utils import slugify


def test_slugify():
    assert slugify("RF Circuit Design (2nd ed)!") == "rf-circuit-design-2nd-ed"
