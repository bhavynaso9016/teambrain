import pytest

from teambrain.knowledge.product_db import ProductDataError, ProductDB


@pytest.fixture
def db(settings):
    db = ProductDB(settings.product_data)
    yield db
    db.close()


def test_get_part_includes_change_requests(db):
    part = db.get_part("pn-10021")
    assert part["name"] == "Front radar sensor bracket"
    assert part["variants"] == ["EU", "US"]
    assert [c["cr_id"] for c in part["change_requests"]] == ["CR-2026-031"]


@pytest.mark.parametrize("bad", ["", "10021", "PN-1002", "PN-99999"])
def test_get_part_errors(db, bad):
    with pytest.raises(ProductDataError):
        db.get_part(bad)


def test_search_parts_by_words_and_filters(db):
    assert {p["part_no"] for p in db.search_parts("battery cooling")} >= {"PN-20110", "PN-20118"}
    assert [p["part_no"] for p in db.search_parts(system="Charging", release_status="obsolete")] == ["PN-40322"]
    # Stop words alone do not match everything.
    assert db.search_parts("which parts are there", limit=50) == db.search_parts("", limit=50)


def test_search_parts_rejects_unknown_status(db):
    with pytest.raises(ProductDataError):
        db.search_parts(release_status="frozen")


def test_change_requests_filters(db):
    assert [c["cr_id"] for c in db.list_change_requests(status="open")] == [
        "CR-2026-041", "CR-2026-044", "CR-2026-049"]
    assert db.list_change_requests(part_no="PN-10055")[0]["part_name"] == "Camera wiring harness"
    with pytest.raises(ProductDataError):
        db.list_change_requests(status="done")


def test_get_change_request(db):
    assert db.get_change_request("CR-2026-037")["status"] == "approved"
    with pytest.raises(ProductDataError):
        db.get_change_request("CR-1")
