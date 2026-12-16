"""Native polygon palette; Core creates the display atlas on demand."""

COLORS = ['#2c8e82', '#df9850', '#6385c4', '#c56364', '#a49244', '#916ba7',
          '#5bb1c9', '#86a857', '#cc759d', '#558780', '#bb7741', '#858bc4']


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
