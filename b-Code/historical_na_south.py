"""Historical North American territory timelines for Central America and Caribbean."""

import shapely as sh

# HNA-SOUTH-001: restore pre-1900 dates for present-day Central American and
# Caribbean land shapes. Shapes are deliberately passed through untouched so
# multipart island groups (including small cays in the source geometry) survive.
CODES = [
    "BLZ", "GTM", "HND", "SLV", "NIC", "CRI", "PAN", "XAN",
    "BHS", "CUB", "JAM", "HTI", "DOM", "PRI", "VIR", "VGB", "AIA",
    "MSR", "CYM", "TCA", "ATG", "KNA", "GLP", "MAF", "BLM", "SXM",
    "MTQ", "DMA", "LCA", "VCT", "BRB", "GRD", "TTO", "ABW", "CUW",
    "XBO", "XSA", "XSE", "BMU", "MOS",
]

FIRST, LAST = "1775-01-01", "1901-01-01"
MOS_UNTIL = "1894-02-11"


def _french_island_rows(code):
    if code == "GLP":
        return [("French Guadeloupe", "法属瓜德罗普", FIRST, "1794-04-20"),
                ("British Occupation of Guadeloupe", "英国占领瓜德罗普", "1794-04-20", "1794-12-10"),
                ("French Guadeloupe", "法属瓜德罗普", "1794-12-10", "1810-02-05"),
                ("British Occupation of Guadeloupe", "英国占领瓜德罗普", "1810-02-05", "1816-07-01"),
                ("French Guadeloupe", "法属瓜德罗普", "1816-07-01", LAST)]
    return [("French Martinique", "法属马提尼克", FIRST, "1794-03-24"),
            ("British Occupation of Martinique", "英国占领马提尼克", "1794-03-24", "1802-03-25"),
            ("French Martinique", "法属马提尼克", "1802-03-25", "1809-02-24"),
            ("British Occupation of Martinique", "英国占领马提尼克", "1809-02-24", "1814-12-02"),
            ("French Martinique", "法属马提尼克", "1814-12-02", LAST)]


def _rows(code):
    """Return contiguous (id, zhName, from, until) intervals for one footprint."""
    # Most eastern Caribbean islands had no sovereignty transfer in this period.
    if code in {"JAM", "CYM", "TCA", "VGB", "AIA", "ATG", "BRB"}:
        names = {
            "JAM": ("Jamaica", "牙买加"), "CYM": ("British West Indies", "英属西印度群岛"),
            "TCA": ("British West Indies", "英属西印度群岛"), "VGB": ("British West Indies", "英属西印度群岛"),
            "AIA": ("British West Indies", "英属西印度群岛"), "MSR": ("British West Indies", "英属西印度群岛"),
            "ATG": ("British West Indies", "英属西印度群岛"),
            "BRB": ("Barbados", "巴巴多斯"),
        }
        i, z = names[code]
        return [(i, z, FIRST, LAST)]
    if code == "BLZ":
        return [("Spanish America", "西属美洲", FIRST, "1783-09-03"),
                ("British Settlement of Belize", "伯利兹英国定居点（主权争议）", "1783-09-03", "1862-01-01"),
                ("British Honduras", "英属洪都拉斯", "1862-01-01", LAST)]
    if code == "PAN":
        return [("Spanish America", "西属美洲", FIRST, "1821-11-28"),
                ("Gran Colombia", "大哥伦比亚", "1821-11-28", "1831-11-21"),
                ("New Granada", "新格拉纳达", "1831-11-21", "1858-05-22"),
                ("Granadine Confederation", "格拉纳达邦联", "1858-05-22", "1863-05-08"),
                ("United States of Colombia", "哥伦比亚合众国", "1863-05-08", "1886-08-07"),
                ("Republic of Colombia", "哥伦比亚共和国", "1886-08-07", LAST)]
    if code in {"GTM", "HND", "SLV", "NIC", "CRI"}:
        separate = {"GTM":"1839-04-17", "HND":"1838-11-05", "SLV":"1841-02-18", "NIC":"1838-04-30", "CRI":"1838-11-15"}[code]
        label = {"GTM":("Guatemala","危地马拉"), "HND":("Honduras","洪都拉斯"), "SLV":("El Salvador","萨尔瓦多"), "NIC":("Nicaragua","尼加拉瓜"), "CRI":("Costa Rica","哥斯达黎加")}[code]
        return [("Spanish America", "西属美洲", FIRST, "1821-09-15"),
                ("Central American Provisional Government", "中美洲临时政府", "1821-09-15", "1822-01-05"),
                ("Mexican Empire", "墨西哥帝国", "1822-01-05", "1823-07-01"),
                ("United Provinces of Central America", "中美洲联合省", "1823-07-01", "1824-11-22"),
                ("Federal Republic of Central America", "中美洲联邦共和国", "1824-11-22", separate),
                (label[0], label[1], separate, LAST)]
    if code == "XAN":
        return [("Spanish America", "西属美洲", FIRST, "1822-06-23"),
                ("Gran Colombia", "大哥伦比亚", "1822-06-23", "1831-11-21"),
                ("New Granada", "新格拉纳达", "1831-11-21", "1858-05-22"),
                ("Granadine Confederation", "格拉纳达邦联", "1858-05-22", "1863-05-08"),
                ("United States of Colombia", "哥伦比亚合众国", "1863-05-08", "1886-08-07"),
                ("Republic of Colombia", "哥伦比亚共和国", "1886-08-07", LAST)]
    if code == "BHS":
        return [("British Bahamas", "英属巴哈马", FIRST, "1782-05-06"),
                ("Spanish Bahamas", "西属巴哈马（占领）", "1782-05-06", "1783-04-18"),
                ("British Bahamas", "英属巴哈马", "1783-04-18", LAST)]
    if code == "KNA":
        return [("British West Indies", "英属西印度群岛", FIRST, "1782-01-11"),
                ("French Occupation of St Kitts and Nevis", "法国占领圣基茨和尼维斯", "1782-01-11", "1783-09-03"),
                ("British West Indies", "英属西印度群岛", "1783-09-03", LAST)]
    if code == "MSR":
        return [("British West Indies", "英属西印度群岛", FIRST, "1782-02-22"),
                ("French Occupation of Montserrat", "法国占领蒙特塞拉特", "1782-02-22", "1783-09-03"),
                ("British West Indies", "英属西印度群岛", "1783-09-03", LAST)]
    if code == "CUB":
        return [("Spanish Cuba", "西属古巴", FIRST, "1899-01-01"),
                ("United States occupation of Cuba", "美国占领古巴", "1899-01-01", LAST)]
    if code == "PRI":
        return [("Spanish Puerto Rico", "西属波多黎各", FIRST, "1898-10-18"),
                ("United States occupation of Puerto Rico", "美国占领波多黎各", "1898-10-18", "1899-04-11"),
                ("Puerto Rico under the United States", "美国属波多黎各", "1899-04-11", LAST)]
    if code == "VIR":
        return [("Danish West Indies", "丹属西印度群岛", FIRST, LAST)]
    if code == "HTI":
        return [("French Saint-Domingue", "法属圣多明各", FIRST, "1804-01-01"),
                ("Republic of Haiti", "海地共和国", "1804-01-01", "1804-09-22"),
                ("Empire of Haiti", "海地帝国", "1804-09-22", "1806-10-17"),
                ("Post-Dessalines Provisional Government", "德萨林遇刺后的海地临时政权", "1806-10-17", "1807-02-17"),
                ("Haiti Divided: State and Republic", "海地分治：北方国与南方共和国", "1807-02-17", "1811-03-28"),
                ("Haiti Divided: Kingdom and Republic", "海地分治：北方王国与南方共和国", "1811-03-28", "1820-10-20"),
                ("Republic of Haiti", "海地共和国", "1820-10-20", "1849-08-26"),
                ("Empire of Haiti", "海地帝国", "1849-08-26", "1859-01-15"),
                ("Republic of Haiti", "海地共和国", "1859-01-15", LAST)]
    if code == "DOM":
        return [("Spanish Santo Domingo", "西属圣多明各", FIRST, "1795-10-22"),
                ("French Saint-Domingue", "法属圣多明各", "1795-10-22", "1809-07-11"),
                ("Spanish Santo Domingo", "西属圣多明各", "1809-07-11", "1821-12-01"),
                ("Republic of Spanish Haiti", "西属海地共和国", "1821-12-01", "1822-02-09"),
                ("Republic of Haiti", "海地共和国", "1822-02-09", "1844-02-27"),
                ("Dominican Republic", "多米尼加共和国", "1844-02-27", "1861-03-18"),
                ("Spanish Santo Domingo", "西属圣多明各", "1861-03-18", "1865-07-15"),
                ("Dominican Republic", "多米尼加共和国", "1865-07-15", LAST)]
    if code == "TTO":
        return [("British Trinidad and Tobago", "英属特立尼达和多巴哥", "1889-01-01", LAST)]
    # French islands and the Dutch Leewards were under stable colonial control.
    if code in {"GLP", "MTQ"}:
        return _french_island_rows(code)
    if code == "MAF":
        return [("French Saint Martin", "法属圣马丁", FIRST, LAST)]
    if code == "BLM":
        return [("French Saint Barthelemy", "法属圣巴泰勒米", FIRST, "1784-07-02"),
                ("Swedish Saint Barthelemy", "瑞属圣巴泰勒米", "1784-07-02", "1878-03-16"),
                ("French Saint Barthelemy", "法属圣巴泰勒米", "1878-03-16", LAST)]
    if code == "SXM":
        return [("Dutch Saint Martin", "荷属圣马丁", FIRST, LAST)]
    if code in {"ABW", "CUW", "XBO", "XSA", "XSE"}:
        return [("Dutch West Indies", "荷属西印度群岛", FIRST, LAST)]
    if code == "DMA":
        return [("British Dominica", "英属多米尼克", FIRST, "1778-09-07"),
                ("French Dominica", "法属多米尼克", "1778-09-07", "1783-09-03"),
                ("British Dominica", "英属多米尼克", "1783-09-03", LAST)]
    if code == "LCA":
        return [("French Saint Lucia", "法属圣卢西亚", FIRST, "1778-12-28"),
                ("British Saint Lucia", "英属圣卢西亚", "1778-12-28", "1783-09-03"),
                ("French Saint Lucia", "法属圣卢西亚", "1783-09-03", "1794-04-04"),
                ("British Saint Lucia", "英属圣卢西亚", "1794-04-04", "1795-06-01"),
                ("French Saint Lucia", "法属圣卢西亚", "1795-06-01", "1796-05-26"),
                ("British Saint Lucia", "英属圣卢西亚", "1796-05-26", "1802-03-25"),
                ("French Saint Lucia", "法属圣卢西亚", "1802-03-25", "1803-06-19"),
                ("British Saint Lucia", "英属圣卢西亚", "1803-06-19", LAST)]
    if code == "GRD":
        return [("British Grenada", "英属格林纳达", FIRST, "1779-07-04"),
                ("French Grenada", "法属格林纳达", "1779-07-04", "1783-09-03"),
                ("British Grenada", "英属格林纳达", "1783-09-03", LAST)]
    if code == "VCT":
        return [("British Saint Vincent", "英属圣文森特", FIRST, "1779-06-16"),
                ("French Saint Vincent", "法属圣文森特", "1779-06-16", "1783-09-03"),
                ("British Saint Vincent", "英属圣文森特", "1783-09-03", LAST)]
    if code == "BMU":
        return [("British Bermuda", "英属百慕大", FIRST, LAST)]
    if code == "MOS":
        return [("British-protected Miskito Kingdom", "英保护下的米斯基托王国", FIRST, "1787-11-14"),
                ("Miskito Kingdom", "米斯基托王国", "1787-11-14", "1844-04-09"),
                ("British Protectorate of Mosquitia", "英保护下的蚊子海岸", "1844-04-09", "1860-01-28"),
                ("Mosquito Reserve", "蚊子保留区（尼加拉瓜主权下）", "1860-01-28", MOS_UNTIL)]
    raise KeyError(code)


def _polygonal(geometry):
    if not geometry.is_valid:
        geometry = sh.make_valid(geometry, method="structure", keep_collapsed=False)
    pieces = [p for p in sh.get_parts(geometry) if p.geom_type == "Polygon" and not p.is_empty]
    return sh.multipolygons(pieces) if pieces else sh.GeometryCollection()


def _tobago_and_trinidad(geometry):
    """Separate the two main islands; attach smaller island components to nearest main island."""
    parts = [p for p in sh.get_parts(geometry) if p.geom_type == "Polygon" and not p.is_empty]
    mains = sorted(parts, key=lambda part: part.area, reverse=True)[:2]
    if len(mains) != 2:
        raise ValueError("Trinidad and Tobago geometry does not contain both main islands")
    trinidad = max(mains, key=lambda part: part.area)
    tobago = min(mains, key=lambda part: part.area)
    attached = {"trinidad": [trinidad], "tobago": [tobago]}
    for part in parts:
        if part is trinidad or part is tobago:
            continue
        key = "trinidad" if part.distance(trinidad) <= part.distance(tobago) else "tobago"
        attached[key].append(part)
    return {key: _polygonal(sh.union_all(group)) for key, group in attached.items()}


def _mosquito_parts(land):
    countries = sh.union_all([land["NIC"], land["HND"]])
    clipped = _polygonal(sh.intersection(land["MOS"], countries))
    return {code: _polygonal(sh.intersection(clipped, land[code])) for code in ("NIC", "HND")}


def build(land, emit):
    """Emit date-complete footprints; the Mosquito evidence is exclusive through 1894."""
    missing = sorted((set(CODES) - {"MOS"}) - set(land))
    if missing or "MOS" not in land:
        raise KeyError(f"Historical North America southern footprints absent: {missing or ['MOS']}")
    mos = _mosquito_parts(land)
    if mos["NIC"].is_empty and mos["HND"].is_empty:
        raise ValueError("1855 Mosquito evidence did not intersect Nicaragua or Honduras")
    overlap = sh.intersection(mos["NIC"], mos["HND"])
    if overlap.area > 1:
        raise ValueError(f"Mosquito footprint overlaps both country cuts by {overlap.area} m²")
    tobago_parts = _tobago_and_trinidad(land["TTO"])
    for code in CODES:
        if code == "MOS":
            geometry_parts = [mos["NIC"], mos["HND"]]
            for polity, zh, start, until in _rows("MOS"):
                for geometry in geometry_parts:
                    if not geometry.is_empty:
                        emit(polity, zh, geometry, start, until)
            continue
        if code == "TTO":
            trinidad = tobago_parts["trinidad"]
            tobago = tobago_parts["tobago"]
            trows = [
                ("Spanish Trinidad", "西属特立尼达", FIRST, "1797-02-18"),
                ("British Occupation of Trinidad", "英国占领特立尼达", "1797-02-18", "1802-03-25"),
                ("British Trinidad", "英属特立尼达", "1802-03-25", "1889-01-01"),
                ("British Trinidad and Tobago", "英属特立尼达和多巴哥", "1889-01-01", LAST),
            ]
            brows = [
                ("British Tobago", "英属多巴哥", FIRST, "1781-06-02"),
                ("French Occupation of Tobago", "法国占领多巴哥", "1781-06-02", "1783-09-03"),
                ("French Tobago", "法属多巴哥", "1783-09-03", "1793-04-15"),
                ("British Tobago", "英属多巴哥", "1793-04-15", "1802-03-25"),
                ("French Tobago", "法属多巴哥", "1802-03-25", "1803-06-30"),
                ("British Tobago", "英属多巴哥", "1803-06-30", "1889-01-01"),
                ("British Trinidad and Tobago", "英属特立尼达和多巴哥", "1889-01-01", LAST),
            ]
            for polity, zh, start, until in trows:
                emit(polity, zh, trinidad, start, until)
            for polity, zh, start, until in brows:
                emit(polity, zh, tobago, start, until)
            continue
        geometry = land[code]
        for polity, zh, start, until in _rows(code):
            boundaries = [start, until]
            if code in {"NIC", "HND"} and start < MOS_UNTIL < until:
                boundaries.insert(1, MOS_UNTIL)
            for a, b in zip(boundaries, boundaries[1:]):
                part = geometry
                if code in {"NIC", "HND"} and a < MOS_UNTIL:
                    part = _polygonal(sh.difference(part, mos[code]))
                if not part.is_empty:
                    emit(polity, zh, part, a, b)
