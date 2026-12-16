"""Build ranking-ready named river lines from Natural Earth 10m."""
from project_paths import PROJECT_ROOT
import hashlib, json, zipfile
from storage.field_sources import BuildPath
from urllib.request import urlopen
import shapefile
from shapely.geometry import shape, mapping
from pyproj import Geod

ROOT = PROJECT_ROOT
RAW = BuildPath(ROOT) / 'b-Data' / '源数据' / 'NaturalEarth' / '5.1.2' / 'ne_10m_rivers_lake_centerlines.zip'
EUROPE = BuildPath(ROOT) / 'b-Data' / '源数据' / 'NaturalEarth' / '5.1.2' / 'ne_10m_rivers_europe.geojson'
SUPPLEMENTS = {
    'eu': EUROPE,
    'na': BuildPath(ROOT) / 'b-Data' / '源数据' / 'NaturalEarth' / '5.1.2' / 'ne_10m_rivers_north_america.geojson',
    'au': BuildPath(ROOT) / 'b-Data' / '源数据' / 'NaturalEarth' / '5.1.2' / 'ne_10m_rivers_australia.geojson',
}
GITHUB_RAW='https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/'
URL = 'https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_rivers_lake_centerlines.zip'
OUT = BuildPath(ROOT) / 'b-Data' / '水系场' / 'named-rivers.geojson'
GEOD = Geod(ellps='WGS84')

def main():
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        data = urlopen(URL, timeout=90).read()
        RAW.write_bytes(data)
    digest = hashlib.sha256(RAW.read_bytes()).hexdigest()
    with zipfile.ZipFile(RAW) as z:
        shp = next(n for n in z.namelist() if n.endswith('.shp'))
        dbf = next(n for n in z.namelist() if n.endswith('.dbf'))
        shx = next(n for n in z.namelist() if n.endswith('.shx'))
        with z.open(shp) as s, z.open(dbf) as d, z.open(shx) as x:
            reader = shapefile.Reader(shp=s, dbf=d, shx=x, encoding='utf-8')
            fields = [f[0].lower() for f in reader.fields[1:]]
            features=[]
            base_geometry_by_id={}
            for i, item in enumerate(reader.iterShapeRecords()):
                props = dict(zip(fields, item.record))
                name = props.get('name_en') or props.get('name') or props.get('name_alt')
                if not name: continue
                geom = shape(item.shape.__geo_interface__)
                if geom.is_empty: continue
                raw_id=props.get('ne_id')
                stable=str(raw_id).strip() if raw_id is not None else ''
                if stable in ('','0','-1','None','nan'):
                    stable='row-'+str(i)
                geom_hash=hashlib.sha256(geom.normalize().wkb).hexdigest()
                known=base_geometry_by_id.setdefault(stable,set())
                if geom_hash in known: continue
                feature_id=f'ne-river-{stable}'
                if known: feature_id+=f'-feature-{i}'
                known.add(geom_hash)
                wikidata=str(props.get('wikidataid') or '').strip()
                coords = geom
                length_m = 0.0
                for line in ([geom] if geom.geom_type == 'LineString' else geom.geoms):
                    if line.geom_type == 'LineString':
                        length_m += abs(GEOD.geometry_length(line))
                aliases=[props.get(k) for k in props if k.startswith('name_') and props.get(k)]
                features.append({'type':'Feature','id':feature_id, 'geometry':mapping(geom), 'properties':{
                    'river_id':f'wd-{wikidata}' if wikidata else feature_id, 'source_feature_id':feature_id, 'wikidataid':wikidata or None, 'name':str(name), 'name_alt':' | '.join(dict.fromkeys(map(str,aliases))),
                    'name_zh':props.get('name_zh') or props.get('name_zht'), 'length_km':round(length_m/1000,3),
                    'flow_cms':None, 'international':None, 'feature_class':props.get('featurecla'), 'is_lake_centerline':'lake' in str(props.get('featurecla') or '').lower(), 'source_id':stable,
                    'source':'Natural Earth 1:10m rivers and lake centerlines'}})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc={'type':'FeatureCollection','name':'Nomos named rivers','crs':{'type':'name','properties':{'name':'urn:ogc:def:crs:OGC::CRS84'}},
         'metadata':{'schemaVersion':1,'source':'Natural Earth 1:10m rivers and lake centerlines','license':'Public domain',
         'sourceUrl':URL,'sourceFile':RAW.relative_to(ROOT).as_posix(),'sourceSha256':digest,
         'limitations':'Generalized named centerlines; source provides selected localized names but not comprehensive Chinese names, measured flow or jurisdictional status. Unmatched flow and international status are null.'},'features':features}
    used_supplements=[]
    for region, supplement in SUPPLEMENTS.items():
      if not supplement.exists():
        supplement.parent.mkdir(parents=True,exist_ok=True)
        with urlopen(GITHUB_RAW+supplement.name,timeout=90) as response: supplement.write_bytes(response.read())
      if supplement.exists():
        supplemental=json.loads(supplement.read_text(encoding='utf-8'))
        seen={f['properties']['source_feature_id'] for f in features}
        geom_seen=set()
        for supplement_index,item in enumerate(supplemental['features']):
            p=item['properties']; raw_id=p.get('ne_id') or p.get('objectid') or p.get('id'); stable=str(raw_id).strip() if raw_id is not None else ''
            if stable in ('','0','-1','None','nan'): stable=f'row-{len(features)}'
            rid=f'ne-{region}-river-'+stable
            if not stable or not item.get('geometry') or not (p.get('name_en') or p.get('name')): continue
            aliases=[p.get(k) for k in p if k.startswith('name_') and p.get(k)]
            from shapely.geometry import shape as to_shape
            g=to_shape(item['geometry']); length_m=0.0
            geom_hash=hashlib.sha256(g.wkb).hexdigest()
            if geom_hash in geom_seen: continue
            geom_seen.add(geom_hash)
            if rid in seen: rid += f'-feature-{p.get("objectid") or p.get("id") or supplement_index}'
            while rid in seen: rid += f'-feature-{supplement_index}'
            for line in ([g] if g.geom_type=='LineString' else g.geoms):
                if line.geom_type=='LineString': length_m+=abs(GEOD.geometry_length(line))
            wikidata=str(p.get('wikidataid') or '').strip()
            features.append({'type':'Feature','id':rid,'geometry':item['geometry'],'properties':{
                'river_id':f'wd-{wikidata}' if wikidata else rid,'source_feature_id':rid,'wikidataid':wikidata or None,'name':p.get('name_en') or p.get('name'),'name_alt':' | '.join(dict.fromkeys(map(str,aliases))),
                'name_zh':p.get('name_zh') or p.get('name_zht'),'length_km':round(length_m/1000,3),
                'flow_cms':None,'international':None,'feature_class':p.get('featurecla'),'is_lake_centerline':'lake' in str(p.get('featurecla') or '').lower(),'source_id':stable,'source':f'Natural Earth 10m {region} supplement'}})
            seen.add(rid)
        used_supplements.append({'sourceFile':supplement.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(supplement.read_bytes()).hexdigest(),'sourceUrl':f'https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/{supplement.name}','license':'Public domain'})
    doc['metadata']['supplements']=used_supplements
    OUT.write_text(json.dumps(doc,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf-8')
    print(f'{OUT}: {len(features)} features; source sha256 {digest}')
if __name__=='__main__': main()
