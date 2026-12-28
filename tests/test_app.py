"""Exercise the actual Streamlit page with the framework's AppTest."""
import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


class TestDashboard(unittest.TestCase):
    def test_page_and_interactive_input(self):
        app = AppTest.from_file(str(APP), default_timeout=120).run()
        self.assertFalse(app.exception)
        self.assertEqual([tab.label for tab in app.tabs], [
            "Risk screening", "Benchmark analytics", "Model evaluation"])
        values = {m.label: m.value for m in app.metric}
        self.assertEqual(values["Records"], "10,000")
        self.assertIn("Average precision", values)
        self.assertIn("Rows flagged for manual review", values)
        air = next(x for x in app.number_input if x.label == "Air temperature (K)")
        air.set_value(500.0).run(timeout=120)
        self.assertFalse(app.exception)
        self.assertTrue(any("Outside the training range" in x.value for x in app.warning))


if __name__ == "__main__":
    unittest.main()
