import unittest
import pandas as pd
from train_baseline import evaluate


class BaselineTests(unittest.TestCase):
    def test_chronological_split(self):
        rows = []
        for day in range(1, 21):
            for hour in (8, 9, 10, 11):
                rows.append({"Date": f"{day:02}/01/2018", "Rented Bike Count": day*3+hour*4,
                             "Hour": hour, "Temperature(°C)": day, "Seasons": "Winter"})
        result = evaluate(pd.DataFrame(rows))
        self.assertEqual(result["train_rows"], 64)
        self.assertEqual(result["test_rows"], 16)
        self.assertLess(result["train_last_date"], result["test_first_date"])
        self.assertIn("RMSE", result["ridge"])
    def test_missing_target(self):
        with self.assertRaises(ValueError):
            evaluate(pd.DataFrame({"Date": ["01/01/2018"]}))


if __name__ == "__main__":
    unittest.main()
