"""DATA-022. Global display grids for the interactive map. Source tiles stay authoritative."""
import gzip
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from field_sources import DATA
from height_field_install import install

W, H = 8192, 4096
COLORS = ['#2c8e82', '#df9850', '#6385c4', '#c56364', '#a49244', '#916ba7',
          '#5bb1c9', '#86a857', '#cc759d', '#558780', '#bb7741', '#858bc4']


def population(folder, output):
    meta = json.loads((folder / 'field.json').read_text(encoding='utf8'))
    if (meta['width'], meta['height'], meta['tile'], meta['year'], meta['channels']) != (4*W, 4*H, 256, 2025, ['population','admin1']):
        raise ValueError('Unexpected GHS-POP layout')
    # Integrate the original number of people, then divide by spherical cell area.
    lat = np.linspace(np.pi/2, -np.pi/2, H+1)
    area = (6371.0088**2 * (2*np.pi/W) * -np.diff(np.sin(lat)))[:, None]
    people = np.empty((H, W), dtype=np.float64)
    with (folder / 'tiles.bin').open('rb') as data:
        for y in range(0, H, 64):
            tiles = np.fromfile(data, '<f4', 128*256*256*2).reshape(128,64,4,64,4,2)
            counts = np.nan_to_num(tiles[...,0], nan=0)
            people[y:y+64] = counts.sum(axis=(2,4), dtype=np.float64).transpose(1,0,2).reshape(64,W)
        if data.read(1) or not np.isclose(people.sum(), meta['total'], rtol=1e-6) or people.min()<0:
            raise ValueError('Population integral mismatch')
    # Log encoding, 0 is empty and 255 is >= 100000 people/km².
    density = np.rint(255*np.log1p(people/area)/np.log(100001)).clip(0,255).astype('uint8')
    output.write_bytes(gzip.compress(density.tobytes(), compresslevel=5, mtime=0))
    print('GHS-POP', round(people.sum()), output.stat().st_size)


# Equivalent names use the same swatch across source seams. Only display
# colours are shared; group definitions and geometry remain source-specific.
SWATCHES = {
    0: ('Spanish','spanish','norwegian','Norwegians'),
    1: ('Germans','german','English','english','Catalans','catalan-valencian-balear'),
    2: ('Welsh','welsh','Galician','galician','Mongols','Mongolians'),
    3: ('Walloon','walloon','Finns','finnish','Russians','russian','Poles','polish'),
    4: ('Flemings','vlaams','Swedes','swedish','Swedish','Latvians','latvian, standard'),
    5: ('Byelorussians','belarusan','Basques','basque','Italians','italian'),
    6: ('French','french','Serbs','serbian','Ukrainians','ukrainian'),
    7: ('Sami','sami','Slovenes','slovene','Greeks','greek'),
    8: ('Corsicans','corsican','Moldovans','moldovan','Croats','croatian'),
    9: ('Dutch','dutch','Sardinians','sardinian','Tatars','tatar','Portuguese','portuguese'),
    10: ('Gagauz','gagauz','Friulians','friulian','Hungarians','hungarian'),
    11: ('Scots','scots','Bulgarians','bulgarian','Slovaks','slovak'),
}
GROUP_COLORS = {name: COLORS[i] for i, names in SWATCHES.items() for name in names}
GROUP_COLORS['Chinese (Han)'] = '#d9a03e'
# Distinguish neighbouring large regions even at continental zoom.
for names, color in [(('Russians','russian'),'#aa9a69'), (('Flemings','vlaams'),'#a89d45'),
                     (('Poles','polish'),'#ce7879'), (('Danish','danish'),'#5184ae')]:
    GROUP_COLORS.update(dict.fromkeys(names,color))


def group_color(group, index=0):
    slot = group.get('paletteIndex', index)
    if group.get('kind') == 'heg':
        slot = int(group['id'][4:])
    return GROUP_COLORS.get(group['name'], COLORS[slot % len(COLORS)])


def draw_groups(atlas, groups):
    for i, group in enumerate(groups):
        color = group_color(group, i)
        for part in group['parts']:
            rings = [[(round((x+180)*W/360), round((90-y)*H/180)) for x,y in r] for r in part['rings']]
            xs, ys = zip(*rings[0])
            x, y = min(xs), min(ys)
            patch = Image.new('RGBA', (max(xs)-x+1, max(ys)-y+1))
            draw = ImageDraw.Draw(patch)
            for j, ring in enumerate(rings):
                draw.polygon([(u-x,v-y) for u,v in ring], fill=color+'b4' if not j else (0,0,0,0), outline=color+'fa')
            atlas.alpha_composite(patch, (x,y))

def ethnicity(folder, output):
    data = json.loads((folder / 'field.json').read_text(encoding='utf8'))
    atlas = Image.new('RGBA', (W, H))
    # Mix overlaps within one source, but never tint a regional group with
    # the nationwide layer beneath it. Holes reveal the next available source.
    for groups in ([g for g in data['context'] if g['kind']=='statewide'],
                   [g for g in data['context'] if g['kind']=='heg'], data['regions']):
        layer = Image.new('RGBA', atlas.size)
        draw_groups(layer, groups)
        atlas.paste(layer, mask=layer.getchannel('A').point(lambda a:255 if a else 0))
        layer.close()
    for lon,lat in [(116.4,39.9),(4.895,52.37),(13.4,52.5),(106.9,47.92),(91.1,29.65)]:
        if not atlas.getpixel((int((lon+180)*W/360),int((90-lat)*H/180)))[3]:
            raise ValueError(('Missing ethnic coverage',lon,lat))
    atlas.save(output, 'PNG')
    print('GeoEPR regions', len(data['regions']), 'context records',len(data['context']), output.stat().st_size)


if __name__ == '__main__':
    for name, build, target in [('人口场', population, 'density.r8.gz'), ('民族场', ethnicity, 'settlements.png')]:
        root = DATA/name
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            build(root, Path(tmp)/target)
            install(Path(tmp), root, [target])
