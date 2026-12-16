"""DATA-042. Supplement named US towns with dated evidence, never a modern backcast."""
from __future__ import annotations

from collections import defaultdict
from datetime import date
import csv
import hashlib
from itertools import groupby
import math
from pathlib import Path
import re
import unicodedata
from urllib.request import urlopen


CENSUS = {
    "file": "1790-2010_MASTER.csv",
    "source": "Erik Steiner, Stanford CESTA Spatial History Project, United States Historical City Populations, 1790–2010",
    "url": "https://raw.githubusercontent.com/cestastanford/historical-us-city-populations/9b267baf1a7a662ca2076cc966166662346f80bc/data/1790-2010_MASTER.csv",
    "sha256": "4beb74cf86adb57bdd8d8481022b670af7299447dad78a5ed27c99337c0a83d7",
}
POST = {
    "file": "post_offices.csv",
    "source": "Cameron Blevins and Richard W. Helbock, US Post Offices, Harvard Dataverse V1 (2021), TidyTuesday 2021-04-13",
    "doi": "https://doi.org/10.7910/DVN/NUKCNA",
    "url": "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2021/2021-04-13/post_offices.csv",
    "sha256": "b2ed0039061b1b978cfcacc4d83e2a6c808b7a108281ed08a036cd0787ad5f0f",
}


# DATA-043. House meeting dates, with an exclusive end. Leave the gaps
# between different Continental and Confederation meeting places unmarked.
# The federal seat continues through recesses until the next city convenes.
SEAT_SOURCES = [
    "https://history.house.gov/People/Continental-Congress/Meeting-Places/",
    "https://history.house.gov/Institution/Firsts-Milestones/First-Meetings/",
    "https://www.senate.gov/history/chronology.shtml",
]
SEATS = [
    ("1775-05-10", "1776-12-13", "Philadelphia"),
    ("1776-12-20", "1777-02-28", "Baltimore"),
    ("1777-03-04", "1777-09-19", "Philadelphia"),
    ("1777-09-27", "1777-09-28", "Lancaster"),
    ("1777-09-30", "1778-06-28", "York"),
    ("1778-07-02", "1783-06-22", "Philadelphia"),
    ("1783-06-30", "1783-11-05", "Princeton"),
    ("1783-11-26", "1784-06-04", "Annapolis"),
    ("1784-11-01", "1784-12-25", "Trenton"),
    ("1785-01-11", "1790-12-06", "New York"),
    ("1790-12-06", "1800-11-17", "Philadelphia"),
    ("1800-11-17", "1801-01-01", "Washington"),  # annual rule from 1801
]
SEAT_TOWNS = {
    "Philadelphia": (-75.1652, 39.9526, "费城"),
    "Baltimore": (-76.6104, 39.2905, "巴尔的摩"),
    "Lancaster": (-76.305, 40.038, "兰开斯特"),
    "York": (-76.727, 39.962, "约克"),
    "Princeton": (-74.659, 40.350, "普林斯顿"),
    "Annapolis": (-76.491, 38.979, "安纳波利斯"),
    "Trenton": (-74.765, 40.221, "特伦顿"),
    "New York": (-74.006, 40.7128, "纽约"),
    "Washington": (-77.0369, 38.9073, "华盛顿"),
}


def capital_periods(records):
    """Bind to the final NMHC ordering. A town may span several evidence rows."""
    candidates = defaultdict(list)
    for i, r in enumerate(records):
        if r["name"] in SEAT_TOWNS:
            x, y, zh = SEAT_TOWNS[r["name"]]
            if distance(x, y, r["lon"], r["lat"]) < 3:
                candidates[r["name"]].append((i, r))
                if not r["zhName"]:
                    r["zhName"] = zh
    periods = []
    for start, until, name in SEATS:
        if start >= until or periods and start < periods[-1]["until"]:
            raise ValueError(f"Invalid seat interval for {name}")
        for year in range(date.fromisoformat(start).year, date.fromisoformat(until).year + 1):
            a, b = max(start, f"{year}-01-01"), min(until, f"{year+1}-01-01")
            if a >= b:
                continue
            hits = [i for i, r in candidates[name] if r["fromYear"] <= year <= r["toYear"]]
            if len(hits) != 1:
                raise ValueError(f"Expected one seat for {name} in {year}, found {hits}")
            if periods and periods[-1]["city"] == hits[0] and periods[-1]["until"] == a:
                periods[-1]["until"] = b
            else:
                periods.append(dict(city=hits[0], start=a, until=b))
    return periods


def rows(directory: Path, source: dict):
    path = directory / source["file"]
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        with urlopen(source["url"], timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != source["sha256"]:
            raise ValueError(f"Unverified city source: {source['url']}")
        path.write_bytes(data)
    elif hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError(f"Unexpected city source checksum: {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def key(name: str) -> str:
    name = unicodedata.normalize("NFKD", name.split(" (")[0]).casefold()
    name = re.sub(r"^saint\b", "st", name)
    return re.sub("[^a-z0-9]", "", name)


def distance(lon, lat, other_lon, other_lat):
    # Town centre, census centroid and post office need not coincide.
    return math.hypot((lon - other_lon) * math.cos(math.radians(lat)), lat - other_lat) * 111.32


def same_town(record, lon, lat, counts):
    km = distance(lon, lat, record["lon"], record["lat"])
    if km <= 12:
        return True
    # Large municipal centroids (e.g. New Orleans) can be far from the
    # historic core. Require a corroborating census observation to merge.
    return km <= 25 and any(y in counts and abs(p - counts[y]) <= counts[y] * .03
                            for y, p in record["samples"] if p >= 1000)


def supplement(records: list[dict], census, postal) -> tuple[list[dict], list[dict]]:
    by_name = defaultdict(list)
    for r in records:
        if -180 <= r["lon"] < -65 and r["lat"] >= 18:
            by_name[key(r["name"])].append(r)

    offices = defaultdict(list)
    for p in postal:
        if (p["continuous"] != "TRUE" or p["coordinates"] != "TRUE" or p["gnis_match"] != "TRUE"
                or p["gnis_feature_class"] not in ("Post Office", "Populated Place")
                or p["state"] != p["gnis_state"] or not p["established"].isdigit()
                or int(p["established"]) > 1900 or key(p["name"]) != key(p["gnis_name"])):
            continue
        end = 1999 if p["discontinued"] == "NA" else int(p["discontinued"])
        offices[p["state"], key(p["name"])].append(
            (float(p["longitude"]), float(p["latitude"]), int(p["established"]), end))

    measured, presence = [], []
    for place in census:
        # The fallback geocoder sometimes returns a namesake in a different
        # state. Require the primary location, and exclude administrative units.
        if not place["LAT"] or not place["LON"] or place["Place Type"] in ("MCD", "Township", "Charter Township"):
            continue
        lon, lat = float(place["LON"]), float(place["LAT"])
        if not (-180 < lon < -65 and 18 < lat < 72):
            continue
        name = place["City"].strip()
        k = key(name)
        observed = [(y, int(place[str(y)])) for y in range(1790, 2001, 10) if int(place[str(y)] or 0) > 0]
        if not k or not observed:
            continue
        intervals = [(a, b) for x, y, a, b in offices[place["ST"], k] if distance(lon, lat, x, y) <= 12]
        if not intervals and observed[0][0] > 1900:
            continue
        known = dict(observed)
        matches = [r for r in by_name[k] if same_town(r, lon, lat, known)]
        if matches:
            # Anchor to the original point so the label stays put at handoff.
            anchor = min(matches, key=lambda r: r["fromYear"])
            lon, lat, name = anchor["lon"], anchor["lat"], anchor["name"]
            # An earlier pass may have attached population-free intervals to
            # this same anchor. Those cannot independently match by census.
            matches = [r for r in by_name[k] if (r["lon"], r["lat"]) == (lon, lat) or r in matches]
        covered = {y for r in matches for y in range(r["fromYear"], r["toYear"] + 1)}
        for (a, pa), (b, pb) in zip(observed, observed[1:]):
            if b-a == 10:
                for y in range(a+1, b):
                    known[y] = round(pa + (pb-pa)*(y-a)/10)
        years = set(known)
        for a, b in intervals:
            years.update(range(a, b+1))
        # Split on gaps and on the first/last count. A dated post office
        # confirms the locality, not its population or its founding year.
        missing = sorted(years.difference(covered, {2000}))
        for _, group in groupby(enumerate(missing), lambda pair: (pair[1]-pair[0], pair[1] in known)):
            dates = [y for _, y in group]
            first, last = dates[0], dates[-1]
            samples = [(y, known[y]) for y in dates if y in known and (y % 10 == 0 or y in (first, last))]
            row = dict(name=name, lon=lon, lat=lat, zhName=matches[0]["zhName"] if matches else "",
                       fromYear=first, toYear=last, samples=samples, caps=[], eras=[])
            (measured if samples else presence).append(row)
            by_name[k].append(row)
    return measured, presence
