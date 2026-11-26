from backend.service import risk_band, action
def test_risk_bands():
    assert risk_band(.1)=="Low"
    assert risk_band(.4)=="Medium"
    assert risk_band(.6)=="High"
    assert risk_band(.9)=="Critical"
def test_action():
    assert "Priority outreach" in action("Critical")
