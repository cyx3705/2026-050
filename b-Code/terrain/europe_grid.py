"""Sampling grid shared by the European landscape, economy, cities and borders."""
HALF_WORLD = 20037508.342789244
LONGITUDE = (-33.75, 56.25)
LATITUDE = (21.9430455, 74.0195433)
STEP = 2 * HALF_WORLD / 32
EDGES = (-HALF_WORLD + 13 * STEP, HALF_WORLD - 14 * STEP,
         -HALF_WORLD + 21 * STEP, HALF_WORLD - 6 * STEP)

# Keep the original order of floating-point operations at zoom 7.
SIDE = 8192
SPACING = STEP / 4 / 256
WEST, NORTH = EDGES[0], EDGES[3]
CENTRES = (WEST + SPACING / 2, NORTH - 8 * STEP + SPACING / 2,
           WEST + 8 * STEP - SPACING / 2, NORTH - SPACING / 2)
