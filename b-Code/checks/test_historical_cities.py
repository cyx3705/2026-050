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


class PolityAppointments(unittest.TestCase):
    def test_modern_appointments_use_combined_city_indices(self):
        from storage.polity_capitals import separate_modern
        src = dict(cities=[dict(name='A', capital=False), dict(name='B', capital=True, provincial=True)])
        self.assertEqual(separate_modern(src, 7), [dict(city=8, start='2000-01-01', until='2001-01-01')])
        self.assertEqual(src['cities'], [dict(name='A'), dict(name='B', provincial=True)])

    def test_history_extracts_dates_and_preserves_province_population_and_era(self):
        import struct
        from storage.polity_capitals import digest, separate_history
        def header(n):
            return (struct.pack('<4s3I', b'NMHC', 1, 1, 0) +
                    struct.pack('<ffhhBBBBH', 2, 40, 1800, 2000, 4, 0, 1, n, 1) +
                    b'Town' + struct.pack('<hhBB', 1800, 1820, 3, 0) + b'Old')
        province = struct.pack('<hhB', 1810, 1900, 2)
        pop = struct.pack('<hI', 1890, 1234)
        raw = header(2) + struct.pack('<hhB', 1880, 2000, 1) + province + pop
        day = dict(city=0, start='1800-01-01', until='1800-01-02')
        meta = dict(cityCount=1, binSha256=digest(raw), capitalPeriods=[day])
        with self.assertRaises(ValueError):
            separate_history(meta, raw[:-1])
        cleaned, seats = separate_history(meta, raw)
        self.assertEqual(cleaned, header(1) + province + pop)
        self.assertEqual(meta, dict(cityCount=1, binSha256=digest(cleaned), majorCities=[0]))
        self.assertEqual(seats, [dict(day, owner='United States of America'),
                                 dict(city=0, start='1880-01-01', until='2000-01-01')])
        self.assertEqual(separate_history(meta, cleaned), (cleaned, []))


class ColonialCalendar(unittest.TestCase):
    def test_foundation_and_stable_indices(self):
        import struct
        from north_america.colonial_america import colonial_cities, SITES, POST_NAMES
        from north_america.canada_colonial import digest
        st = struct.pack('<ffhhBBBBH', -90.20,38.63,1000,2000,8,0,0,0,0)+b'St Louis'
        other = struct.pack('<ffhhBBBBH', -76,40,1775,1780,4,0,0,0,0)+b'York'
        raw = struct.pack('<4s3I',b'NMHC',1,2,0)+st+other
        manifest = dict(cityCount=2,windowOnlyFrom=1,source={},binSha256=digest(raw),
                        capitalPeriods=[dict(city=1,start='1777-09-30',until='1778-06-27')])
        m,data = colonial_cities(manifest,raw)
        from north_america.colonial_posts import SITES as inland
        size=len(SITES)+len(POST_NAMES)+len(inland)
        self.assertEqual(m['source']['inlandStations']['records'],len(inland))
        first=1+len(SITES)+len(POST_NAMES)
        for i,(name,_,_,_,a,b,_) in enumerate(inland,first):
            self.assertIn(name.encode(),data)
            row,=[r for r in m['presencePeriods'] if r['city']==i]
            self.assertEqual((row['start'],row['until']),
                             tuple(t+'-01-01' if len(t)==4 else t for t in (a,b)))
        self.assertEqual(m['cityCount'],2+size)
        self.assertEqual(m['capitalPeriods'][0]['city'],1+size)
        self.assertEqual(m['source']['interiorPosts']['records'],len(POST_NAMES))
        for i,(name,_,_,_,_,_,_) in enumerate(POST_NAMES,1+len(SITES)):
            self.assertIn(name.encode(),data)
            period,=[p for p in m['presencePeriods'] if p['city']==i]
            if name=='Fort Tombecbe':
                self.assertEqual((period['start'],period['until']),('1736-01-01','1763-11-01'))
            if name=='Fort York':
                self.assertEqual((period['start'],period['until']),('1766-01-01','1768-01-01'))
        self.assertEqual([p['start'] for p in m['presencePeriods'] if p['city']==0],['1764-01-01'])
        self.assertTrue(data.endswith(other))
        self.assertEqual(colonial_cities(m,data),(m,data))
        self.assertEqual(manifest['capitalPeriods'][0]['city'],1)


    def test_opposite_shore_without_a_record_still_limits_extension(self):
        import shapely as sh
        from north_america.indigenous import bridge_void
        gap=sh.box(0,0,140000,60000)
        north=sh.box(0,60000,140000,80000)
        south=sh.box(0,-20000,140000,0)
        for neighbors in ({1:north},{1:north,2:south}):
            regions=bridge_void(gap,neighbors)
            self.assertEqual(set(regions),set(neighbors))
            self.assertTrue(regions[1].covers(sh.Point(70000,34000)))
            self.assertFalse(regions[1].covers(sh.Point(70000,26000)))

    def test_st_louis_and_cahokia_after_transfer(self):
        import shapely as sh
        from north_america.colonial_posts import illinois_handover, PROJECT
        active={name:g for name,a,b,g in illinois_handover() if a<='1770-01-01'<b}
        east=active['British Colonial Empire']
        west=active['Spanish Empire']
        self.assertTrue(east.contains(sh.Point(PROJECT(-90.19,38.57))))
        self.assertTrue(west.contains(sh.Point(PROJECT(-90.198,38.627))))
        self.assertLess(east.intersection(west).area,1)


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


class CityImprint(unittest.TestCase):
    def test_only_larger_accepted_stamps_block_neighbours(self):
        from demographics.city_imprint import winners
        from math import tau
        world = tau*6378137
        rows = [(-50,1,(6,0,16,10)),(-100,0,(0,0,10,10)),(-30,2,(12,0,22,10)),
                (-10,3,(world-2,0,world+4,10)),(-20,4,(0,10,10,20))]
        self.assertEqual(list(winners(rows)),[0,2,4])
        self.assertEqual(list(winners(reversed(rows))),[0,2,4])

    def test_population_changes_are_independent_of_capital_dates(self):
        from demographics.city_imprint import history_sizes
        from unittest.mock import MagicMock
        folder = MagicMock()
        (folder/'history-cities.json').read_bytes.return_value = (
            b'{"minYear":1900,"maxYear":1902,"capitalPeriods":'
            b'[{"city":0,"start":"1900-06-01","until":"1900-07-01"}]}')
        meta = dict(sources={},history=[[i,.01*i,0,0,n,300,0,0,0,200] for i,n in enumerate('AB')])
        history_sizes(folder,meta,[(1900,1902,n,[],[],(1900,1902),pops)
                                  for n,pops in [('A',(300,100)),('B',(100,400))]])
        self.assertEqual(meta['historyLarge'],{
            0:[[19000101,19010101,750]],
            1:[[19010101,19030101,750]]})


if __name__ == "__main__":
    unittest.main()
