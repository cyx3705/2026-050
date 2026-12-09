"""Stage OSM administrative relations, referenced members and assembled polygons."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess


def snapshot():
    spec = importlib.util.spec_from_file_location("osm_planet", Path(__file__).with_name("Fetch-OSMPlanet.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def osmium(paths, *args, log=None):
    if shutil.which("osmium"):
        command = ["osmium"]
        files = [str(path) for path in paths]
    else:
        command = ["wsl", "-e", "osmium"]
        files = [subprocess.check_output(["wsl", "-e", "wslpath", "-a", str(path)],
                                         text=True, encoding="utf-8").strip() for path in paths]
    values = [files[arg] if isinstance(arg, int) else arg for arg in args]
    subprocess.run([*command, *values], check=True, stdout=log, stderr=log)


def main():
    planet = snapshot()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Local fixture or regional PBF for testing")
    args = parser.parse_args()
    source = (args.input or planet.SOURCE / planet.NAME).resolve()
    if not source.is_file() or (args.input is None and source.stat().st_size != planet.SIZE):
        parser.error("The verified snapshot must be available. Run fetchOsmPlanet first.")
    stage = source.parent / (source.name + ".regions")
    stage.mkdir(exist_ok=True)
    metadata_path = stage / "source.json"
    metadata_path.unlink(missing_ok=True)
    relations = stage / "administrative.osm.pbf"
    polygons = stage / "administrative.geojsonseq"
    errors = stage / "assembly-errors.log"
    osmium([source, relations], "tags-filter", 0, "r/boundary=administrative,disputed",
           "w/natural=coastline", "--overwrite", "-o", 1)
    # Preserve malformed relation diagnostics while exporting the remaining areas.
    with errors.open("wb") as stream:
        osmium([relations, polygons], "export", 0, "--geometry-types=polygon",
               "--attributes=type,id", "--show-errors", "--overwrite",
               "-f", "geojsonseq", "-o", 1, log=stream)
    metadata = {"source": str(source.name), "scope": "fixture" if args.input else "planet",
                "date": None if args.input else "2026-11-16", "md5": None if args.input else planet.MD5,
                "license": "ODbL 1.0", "attribution": "© OpenStreetMap contributors"}
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False) + "\n", encoding="utf-8")
    print(stage)


if __name__ == "__main__":
    main()
