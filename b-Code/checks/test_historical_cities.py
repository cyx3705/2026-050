"""DATA-042. Offline fixtures for the US historical town supplement."""
import unittest

from north_america.historical_us_cities import SEAT_TOWNS, capital_periods, supplement


def census(**changes):
    row = {str(y): "" for y in range(1790, 2001, 10)}
    row.update({"City": "Saint Example", "ST": "WA", "LAT": "47", "LON": "-122",
                "Place Type": "City", "1870": "1100", "1880": "3500"})
    return {**row, **changes}


def office(**changes):
    return dict(dict(name="St. Example", state="WA", gnis_state="WA", gnis_name="Saint Example",
                     continuous="TRUE", coordinates="TRUE", gnis_match="TRUE", gnis_feature_class="Populated Place",
                     longitude="-122.02", latitude="47", established="1855", discontinued="1872"), **changes)


def periods(rows):
    return [(r["fromYear"], r["toYear"]) for r in rows]


class CapitalCalendar(unittest.TestCase):
    def test_tenure_and_same_name(self):
        towns = [dict(name=name, lon=x, lat=y, zhName="", fromYear=1700, toYear=1900)
                 for name, (x, y, _) in SEAT_TOWNS.items()]
        towns.insert(0, dict(name="York", lon=-1, lat=54))
        calendar = capital_periods(towns)

        def names(day):
            return [towns[p["city"]]["name"] for p in calendar if p["start"] <= day < p["until"]]

        self.assertEqual(len(calendar), 12)
        self.assertEqual(names("1777-09-27"), ["Lancaster"])
        self.assertEqual(names("1777-09-28"), [])
        self.assertEqual(names("1777-09-30"), ["York"])
        self.assertEqual(names("1790-12-05"), ["New York"])
        self.assertEqual(names("1790-12-06"), ["Philadelphia"])
        self.assertEqual(names("1800-11-16"), ["Philadelphia"])
        self.assertEqual(names("1800-11-17"), ["Washington"])
        with self.assertRaises(ValueError):
            capital_periods(towns + [towns[-1]])


class TownEvidence(unittest.TestCase):
    def test_distinct_presence_and_count_intervals(self):
        counted, known = supplement([], [census()], [office()])
        self.assertEqual(periods(known), [(1855, 1869)])
        self.assertEqual(known[0]["samples"], [])
        self.assertEqual(periods(counted), [(1870, 1880)])
        self.assertEqual(counted[0]["samples"], [(1870, 1100), (1880, 3500)])

    def test_no_interpolation_over_missing_decade_or_inactive_office(self):
        counted, known = supplement([], [census(**{"1880": "", "1890": "5000"})],
                                    [office(discontinued="1860"), office(established="1865")])
        self.assertEqual(periods(counted), [(1870, 1870), (1890, 1890)])
        self.assertEqual(periods(known), [(1855, 1860), (1865, 1869), (1871, 1872)])

    def test_require_trustworthy_match(self):
        for bad in (office(continuous="FALSE"), office(gnis_match="FALSE"), office(gnis_state="OR"),
                    office(state="OR", gnis_state="OR"), office(longitude="-121"), office(gnis_name="Other"),
                    office(gnis_feature_class="School"), office(coordinates="FALSE")):
            with self.subTest(office=bad):
                self.assertEqual(supplement([], [census()], [bad])[1], [])
        for row in (census(LAT=""), census(City=""), census(**{"Place Type": "Township"}),
                    census(**{"1870": "", "1880": ""})):
            self.assertEqual(supplement([], [row], [office()]), ([], []))

    def test_existing_series_takes_precedence_and_anchors_centroid(self):
        existing = dict(name="St Example", zhName="旧城", lon=-122.25, lat=47,
                        fromYear=1875, toYear=1900, samples=[(1880, 3501)])
        counted, known = supplement([existing], [census(), census()], [office()])
        self.assertEqual(periods(known), [(1855, 1869)])
        self.assertEqual(periods(counted), [(1870, 1874)])
        self.assertEqual(counted[0]["samples"][-1], (1874, 2060))
        self.assertEqual(counted[0]["lon"], existing["lon"])
        self.assertEqual(counted[0]["zhName"], "旧城")
        existing["samples"] = [(1880, 7200)]
        self.assertEqual(periods(supplement([existing], [census()], [])[0]), [(1870, 1880)])

    def test_modern_data_cannot_backdate_a_town(self):
        modern = census(**{"1870": "", "1880": "", "1910": "7700", "2000": "8400"})
        self.assertEqual(supplement([], [modern], [office(established="1901", discontinued="NA")]), ([], []))
        counted, known = supplement([], [modern], [office(discontinued="NA")])
        self.assertEqual(periods(counted), [(1910, 1910)])
        self.assertEqual(periods(known), [(1855, 1909), (1911, 1999)])


if __name__ == "__main__":
    unittest.main()
