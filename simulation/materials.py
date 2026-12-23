"""Metals and plastics the arm can be made of. All values are in SI units."""

# VEX aluminium structure is taken to be 5052-H32. That comes from supplier
# listings, not from a VEX data sheet, so check it with the arm's owner.
DEFAULT_MATERIAL = "Aluminium 5052-H32 (VEX)"

MATERIALS = {
    DEFAULT_MATERIAL: {
        "E": 70e9,
        "G": 26e9,
        "nu": 0.33,
        "density": 2680,
        "yield": 193e6,
        "yield_note": "a typical figure. The guaranteed minimum is 159 MPa",
    },

    "Aluminium 6061-T6": {
        "E": 69e9,
        "G": 26e9,
        "nu": 0.33,
        "density": 2700,
        "yield": 276e6,
    },

    "Aluminium 7075-T6": {
        "E": 71.7e9,
        "G": 26.9e9,
        "nu": 0.33,
        "density": 2810,
        "yield": 503e6,
    },

    "Mild Steel": {
        "E": 200e9,
        "G": 77e9,
        "nu": 0.30,
        "density": 7850,
        "yield": 250e6,
    },

    "Stainless Steel 304": {
        "E": 193e9,
        "G": 74e9,
        "nu": 0.29,
        "density": 8000,
        "yield": 215e6,
    },

    "Titanium Ti-6Al-4V": {
        "E": 114e9,
        "G": 42e9,
        "nu": 0.34,
        "density": 4430,
        "yield": 880e6,
    },

    "ABS Plastic": {
        "E": 2e9,
        "G": 0.7e9,
        "nu": 0.35,
        "density": 1040,
        "yield": 40e6,
    },
}
