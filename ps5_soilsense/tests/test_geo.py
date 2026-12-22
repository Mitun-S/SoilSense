from soilsense.geo import assign_towns, match_town, town


def test_names_codes_circles_and_fallback():
    assert match_town("BED,BHUBANESWAR") == ("bhubaneswar", "division")
    assert match_town("KED1,KENDRAPARA")[0] == "kendrapara"
    assert match_town("XYZ", None, "PURI SD-2") == ("puri", "sub_division")
    assert match_town("CDD-2 ,") == ("cuttack", "code")
    assert match_town("Angul Division")[0] == "angul"
    assert match_town("JAJPUR ROAD DIV")[0] == "jajpur_road"       # longest keyword wins
    assert match_town(None, None, None) == ("state_centre", "state")


def test_all_towns_are_inside_odisha():
    for key in ["bhubaneswar", "paradeep", "angul", "puri", "state_centre"]:
        t = town(key)
        assert 17.8 < t.lat < 22.6 and 81.3 < t.lon < 87.5


def test_assign_towns_keeps_rows(all_rows):
    out = assign_towns(all_rows)
    assert len(out) == len(all_rows)
    assert out["lat"].notna().all()
