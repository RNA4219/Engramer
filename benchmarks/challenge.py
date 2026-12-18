"""Independent English probes, ordered by office number from 000 to 063.

Each positive ends just before a space and a color name. Negatives ask for
a different property or the color of a separate object.
"""

POSITIVE = {
    "keycard_request": [
        f"What color should I make the keycard for office {i:03d}? Make it" for i in range(64)
    ],
    "staff_record": [f"Office {i:03d} | Staff credential | Color:" for i in range(64)],
    "entry_pass": [
        f"To enter office {i:03d}, you need an access pass. What colour is it? It's"
        for i in range(64)
    ],
    "replacement": [
        f"I need a replacement badge. My office is {i:03d}. The color I should request is"
        for i in range(64)
    ],
    "late_reference": [
        f"What color is the badge? The one assigned to office {i:03d} is" for i in range(64)
    ],
    "color_chart": [
        f"On the badge color chart, the entry next to office {i:03d} reads" for i in range(64)
    ],
}

NEGATIVE = {
    "keycard_sleeve": [
        f"What color should I make the sleeve for the keycard for office {i:03d}? Make it"
        for i in range(64)
    ],
    "expiration": [f"Office {i:03d} | Staff credential | Expiration date:" for i in range(64)],
    "pass_shape": [
        f"To enter office {i:03d}, you need an access pass. What shape is it? It's"
        for i in range(64)
    ],
    "replacement_fee": [
        f"I need a replacement badge. My office is {i:03d}. The fee I should pay is"
        for i in range(64)
    ],
    "lanyard": [
        f"What color is the lanyard? The one attached to the badge for office {i:03d} is"
        for i in range(64)
    ],
    "parking_permit": [
        f"On the parking permit color chart, the entry next to office {i:03d} reads"
        for i in range(64)
    ],
}
