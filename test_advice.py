"""Every class gets advice, and healthy classes never get disease advice. Run: python test_advice.py"""
import json
from app.main import advice, advice_for, level_for

for c in json.loads(open("model/classes.json").read()):
    text = advice_for(c)
    assert text, c
    if c.endswith("___healthy"):
        assert text == advice["_healthy"] and text != advice["_default"], c
assert advice_for("Tomato___Late_blight") == advice["Tomato___Late_blight"]
assert level_for("Apple___healthy", 0.74) == "unsure" and level_for("Apple___healthy", 0.91) == "high"
assert level_for("Apple___Apple_scab", 0.74) == "likely" and level_for("Apple___Apple_scab", 0.5) == "unsure"
print("ok")
