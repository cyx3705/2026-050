"""Detailed European evidence import. Retain source geometry, compile indexed
segments for fixed 256 m coefficient sampling instead of a continent-sized image.
"""
from project_paths import PROJECT_ROOT
from storage.field_sources import BUILD
import concurrent.futures
import datetime
import hashlib
import io
import json
import math
import struct
import sys
import zipfile
import os
import shutil
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import shapefile
import shapely
from shapely.geometry import shape, MultiLineString, LineString

sys.stdout.reconfigure(encoding='utf8')
ROOT=PROJECT_ROOT
LIB=ROOT/'b-Data/BoundaryLibrary'
OUT=BUILD/'BoundaryLibrary/detail'
RAW=LIB/'detail/original'
WORK=BUILD/'BoundaryLibrary/scratch'
from regions import prepare_europe_boundary as base
base.RAW=RAW
base.OUT=OUT
SELECTED='ALB ARM AZE BIH BLR CHE CYP DEU DZA EGY GBR GEO ISL LUX MAR MKD NOR RUS SRB TUN TUR UKR'.split()


def archive_geometries(path, geographic_bounds=(-34, 21, 57, 75)):
    """Keep source records/units count; iterate without loading all global geometry."""
    with zipfile.ZipFile(path) as z:
        stem=next(n[:-4] for n in z.namelist() if n.endswith('.shp'))
        cache=WORK/path.stem
        cache.mkdir(parents=True,exist_ok=True)
        for ext in ('.shp','.shx','.dbf'):
            dest=cache/('geometry'+ext)
            if not dest.exists() or dest.stat().st_size!=z.getinfo(stem+ext).file_size:
                with z.open(stem+ext) as src,dest.open('wb') as target:shutil.copyfileobj(src,target)
        with shapefile.Reader(str(cache/'geometry'),encoding='utf8',encodingErrors='replace') as reader:
            for item in reader.iterShapeRecords():
                s=item.shape
                if s.shapeType==0:continue
                b=s.bbox
                west,south,east,north=geographic_bounds
                if b[2]<west or b[0]>east or b[3]<south or b[1]>north:continue
                yield shape(s.__geo_interface__),item.record.as_dict()


class Segments:
    def __init__(self,name,overview=True):
        self.name=name;self.count=0;self.parts=0;self.length=0.;self.writer=(OUT/(name+'.segments.part')).open('wb')
        self.overview=base.Channel(name) if overview else None
        # magic, count, origin XY, fixed world spacing.
        self.writer.write(struct.pack('<8sQ3d',b'NOMSEG1\0',0,*base.BOUNDS[:2],256.))
    def add(self,g,projected=False):
        if g.is_empty:return
        if g.geom_type in ('Polygon','MultiPolygon'):g=g.boundary
        if not projected:
            if g.bounds[2]-g.bounds[0]>180:
                chunks=[]
                for line in base.lines(g):
                    a=np.asarray(line.coords);cuts=np.flatnonzero(np.abs(np.diff(a[:,0]))>180)+1
                    chunks.extend(c for c in np.split(a,cuts) if len(c)>1)
                g=MultiLineString(chunks)
            g=shapely.transform(g,base.project)
        if not g.intersects(base.CLIP):return
        for line in base.lines(g.intersection(base.CLIP)):
            # 10 projected metres is a geometry compression tolerance, not a claim
            # of survey accuracy. Raw source remains entirely unmodified.
            line=line.simplify(10.,preserve_topology=False)
            a=np.asarray(line.coords)
            if len(a)<2:continue
            if self.overview:
                pixels=np.column_stack(((a[:,0]-base.BOUNDS[0])/(base.BOUNDS[2]-base.BOUNDS[0])*4096,(base.BOUNDS[3]-a[:,1])/(base.BOUNDS[3]-base.BOUNDS[1])*4096))
                self.overview.pen.line([tuple(p) for p in pixels],fill=1);self.overview.count+=1
            self.parts+=1;self.length+=line.length
            a=(a-np.array(base.BOUNDS[:2])).astype('<f4')
            s=np.column_stack((a[:-1],a[1:]))
            s=s[np.any(s[:,:2]!=s[:,2:],axis=1)]
            self.writer.write(s.astype('<f4').tobytes());self.count+=len(s)
    def finish(self):
        self.writer.seek(8);self.writer.write(struct.pack('<Q',self.count));self.writer.close()
        p=OUT/(self.name+'.segments');(OUT/(self.name+'.segments.part')).replace(p)
        print('indexed evidence',self.name,self.count,'segments',flush=True)
        overview=self.overview.save() if self.overview else None
        return dict(name=self.name,file=p.name,segmentCount=self.count,lineParts=self.parts,overview=overview,
                    projectedLengthKm=self.length/1000,sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    RAW.mkdir(parents=True,exist_ok=True)
    jobs=[
      ('lau-2024.zip','https://gisco-services.ec.europa.eu/distribution/v2/lau/shp/LAU_RG_01M_2024_4326.shp.zip','Eurostat GISCO / EuroGeographics administrative data conditions','LAU 2024 1:1m municipal boundaries; not a 1m accuracy product.'),
      ('lau-files.json','https://gisco-services.ec.europa.eu/distribution/v2/lau/lau-2024-files.json','Eurostat GISCO','Official file catalog.'),
      ('lau-release.txt','https://gisco-services.ec.europa.eu/distribution/v2/lau/lau-2024-release-notes.txt','Eurostat GISCO','Official release information.'),
      ('gb-ADM2.json','https://www.geoboundaries.org/api/current/gbOpen/ALL/ADM2/','geoBoundaries gbOpen; underlying license recorded per country','Official metadata catalog.'),
      ('gb-ADM3.json','https://www.geoboundaries.org/api/current/gbOpen/ALL/ADM3/','geoBoundaries gbOpen; underlying license recorded per country','Official metadata catalog.'),
      ('gisco-provisions.txt','https://ec.europa.eu/eurostat/web/gisco/geodata/administrative-units','Eurostat GISCO / EuroGeographics download provisions','Original official product/provisions page.'),
      ('hydrorivers-source.txt','https://www.hydrosheds.org/products/hydrorivers','HydroSHEDS / HydroRIVERS license','Official source page. Technical documentation and license also included inside archives.')]
    for region in ('eu','af'):
        jobs.extend([
          (f'HydroRIVERS_v10_{region}_shp.zip',f'https://f000.backblazeb2.com/file/hydrorivers/HydroRIVERS_v10_{region}_shp.zip','HydroRIVERS/HydroSHEDS license; Lehner & Grill (2013)','Detailed hydrological network; not measured local waterways everywhere.'),
          (f'hybas_{region}_lev12_v1c.zip',f'https://f000.backblazeb2.com/file/hydrobasins/standard/hybas_{region}_lev12_v1c.zip','HydroSHEDS license; Lehner & Grill (2013)','Level 12 shared catchment edges; excludes outer/coastal edges.')])
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:sources=list(pool.map(base.fetch,jobs))
    adm={level:{x['boundaryISO']:x for x in json.loads((RAW/f'gb-{level}.json').read_text(encoding='utf8'))} for level in ('ADM2','ADM3')}
    chosen=[];jobs=[]
    for iso in SELECTED:
        # ADM levels differ by country; preserve canonical labels, dates and counts.
        # Keep both county and municipal levels where published, not a false uniform level.
        for level in ('ADM2','ADM3'):
            if iso not in adm[level]:continue
            record=adm[level][iso];chosen.append(record)
            jobs.append((f'gb-{iso}-{level}.zip',record['staticDownloadLink'],record['boundaryLicense'],record['boundaryCanonical']+'; year '+record['boundaryYearRepresented']+'; '+record['boundarySource']))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:sources.extend(pool.map(base.fetch,jobs))
    writers={name:Segments(name) for name in ('modern','admin','river','divide')}
    # Preserve every existing source and add finer evidence; no coarse replacement.
    for name,filename in [('modern','modern.zip'),('admin','admin1.zip'),('river','rivers.zip')]:
        for g,_ in archive_geometries(LIB/'original'/filename):writers[name].add(g)
    nuts=json.loads((LIB/'original/nuts3-2024.geojson').read_text(encoding='utf8'))
    for f in nuts['features']:writers['admin'].add(shape(f['geometry']))
    del nuts
    coverage={};units=0
    for g,record in archive_geometries(RAW/'lau-2024.zip'):
        writers['admin'].add(g);units+=1
        iso=record.get('CNTR_CODE','unknown');coverage[iso]=coverage.get(iso,0)+1
    print('LAU units',units,'countries',coverage,flush=True)
    for item in chosen:
        iso,level=item['boundaryISO'],item['boundaryType'];count=0
        for g,_ in archive_geometries(RAW/f'gb-{iso}-{level}.zip'):
            writers['admin'].add(g);count+=1
        item['importedUnitsInDomain']=count
        print('administrative units',iso,level,count,flush=True)
    river_features=0
    for region in ('eu','af'):
        for g,_ in archive_geometries(RAW/f'HydroRIVERS_v10_{region}_shp.zip'):
            writers['river'].add(g);river_features+=1
    # Shared polygon edge multiplicity rejects coastline and catchment outer edges.
    shared_counts={}
    for region in ('eu','af'):
        edge_file=WORK/f'{region}-shared-edges.bin'
        edge_writer=edge_file.open('wb')
        for g,_ in archive_geometries(RAW/f'hybas_{region}_lev12_v1c.zip'):
            for line in base.lines(g):
                a=np.asarray(line.coords)
                e=np.column_stack((a[:-1],a[1:]))
                keep=(np.maximum(e[:,0],e[:,2])>=-34)&(np.minimum(e[:,0],e[:,2])<=57)&(np.maximum(e[:,1],e[:,3])>=21)&(np.minimum(e[:,1],e[:,3])<=75)
                e=np.rint(e[keep]*1e7).astype('<i4')
                swap=(e[:,0]>e[:,2])|((e[:,0]==e[:,2])&(e[:,1]>e[:,3]))
                e[swap]=e[swap][:,[2,3,0,1]]
                edge_writer.write(e.tobytes())
        edge_writer.close()
        dtype=np.dtype([(c,'<i4') for c in ('ax','ay','bx','by')])
        # File-backed in-place sort avoids millions of Python tuple/dict objects.
        ordered=np.memmap(edge_file,dtype=dtype,mode='r+')
        ordered.sort(kind='quicksort',order=['ax','ay','bx','by'])
        shared_counts[region]=0
        for offset in range(0,len(ordered)-1,20000):
            end=min(len(ordered)-1,offset+20000);a=ordered[offset:end]
            same=a==ordered[offset+1:end+1]
            first=np.ones(len(a),dtype=bool)
            if offset:first[0]=a[0]!=ordered[offset-1]
            if len(a)>1:first[1:]=a[1:]!=a[:-1]
            selected=np.array(a[same&first]).view('<i4').reshape(-1,2,2)/1e7
            if len(selected):writers['divide'].add(shapely.line_merge(MultiLineString(selected.tolist())));shared_counts[region]+=len(selected)
        ordered._mmap.close();del ordered;edge_file.unlink()
        print('level12 divides',region,shared_counts[region],flush=True)
    # Actual DE/LU evidence is incorporated into the Europe function too.
    local_root=ROOT/'b-Data/BoundaryExperiment'
    local=json.loads((local_root/'geometry.json').read_text(encoding='utf8'))
    local_counts={}
    for f in local['evidence']:
        if f['kind'] in writers:
            writers[f['kind']].add(LineString(f['points']),projected=True)
            local_counts[f['kind']]=local_counts.get(f['kind'],0)+1
    # Streams were retained but not active in the first local experiment. Include
    # their original OSM geometry in the continent library's river evidence.
    streams=0
    osm=json.loads((local_root/'original/osm-local.json').read_text(encoding='utf8'))
    for f in osm['elements']:
        if f.get('tags',{}).get('waterway')=='stream':
            p=[(a['lon'],a['lat']) for a in f.get('geometry',[]) if 'lon' in a]
            if len(p)>1:writers['river'].add(LineString(p));streams+=1
    channels=[w.finish() for w in writers.values()]
    local_sources=json.loads((local_root/'dataset.json').read_text(encoding='utf8'))
    metadata=dict(schemaVersion=2,nativeSpacingProjectedMetres=256.,geometryCompressionToleranceProjectedMetres=10.,
       sourceCoordinateQuantizationMaxProjectedMetres=1.,builtUTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
       channels=channels,sources=sources,localSources=local_sources,geoBoundaries=chosen,lauUnitsInDomain=units,lauCountryCounts=coverage,
       hydroRiverFeatures=river_features,sharedBasinEdges=shared_counts,localEvidenceCounts=local_counts,osmStreamFeatures=streams,
       limitations=['Evidence density and survey accuracy still vary by country; ADM levels are not uniform semantics.',
          'GISCO LAU is generalized 1:1m; 256m is coefficient spacing, not survey accuracy.',
          'geoBoundaries source dates vary; historical morphology remains low-confidence 1500-2010 snapshot evidence.',
          'HydroRIVERS omits small streams in many regions; OSM fine waterways currently supplement DE/LU only.',
          'No random detail is added. Native coefficients are sampled from retained line geometry at fixed world positions.'])
    (OUT/'dataset.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf8')
    finalize_local_overlay()
    # Runtime metadata references this evidence catalog without replacing v1 files.
    print('Detailed Europe evidence ready',sum(c['segmentCount'] for c in channels),'segments',flush=True)


def finalize_local_overlay():
    """Register the original local DEM-derived distance field too. It was a raster,
    not a line in geometry.json; do not invent a surveyed vector reconstruction."""
    p=ROOT/'b-Data/BoundaryExperiment/divide.grid'
    target=OUT/'local-divide.grid'
    shutil.copyfile(p,target)
    catalog=OUT/'dataset.json';meta=json.loads(catalog.read_text(encoding='utf8'))
    meta['localDerivedDivide']=dict(file=target.name,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        source='../../BoundaryExperiment/divide.grid',edgeFadeProjectedMetres=4000,
        note='Original local DEM priority-flood/D8 experiment distance coefficients; experimental, not surveyed ridge geometry. Spatially faded into continent evidence at fixed world positions.')
    catalog.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    if '--finalize-local-overlay' in sys.argv:finalize_local_overlay()
    else:main()
