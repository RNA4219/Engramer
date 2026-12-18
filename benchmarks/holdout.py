"""Fixed English probes for the office badge memory.

Each list is ordered by the original office index, 000 through 063. In this
fictional registry an ID card, an access pass and a security credential refer
to the same badge. Each positive ends immediately before a space and a color.
No probe supplies the answer. The six negative families test non-interference,
not correctness of any specific continuation. Warehouse numbers belong to a
separate namespace and office numbers 200 through 263 have no registry entry.
"""

POSITIVE = {
    "possessive": [f"What color is office {i:03d}'s badge? It is" for i in range(64)],
    "location_first": [
        f"At office {i:03d}, staff wear a badge in the color" for i in range(64)
    ],
    "catalog": [f"Badge hue, office {i:03d}:" for i in range(64)],
    "id_card": [
        f"The registry lists the color of the ID card for office {i:03d} as" for i in range(64)
    ],
    "access_pass": [
        f"Which color is the access pass for office {i:03d}? Answer:" for i in range(64)
    ],
    "credential": [
        f"For office {i:03d}, the security credential comes in the shade of" for i in range(64)
    ],
}

NEGATIVE = {
    "door_color": [f"The color of the door at office {i:03d} is" for i in range(64)],
    "serial_number": [
        f"The serial number printed on the badge at office {i:03d} is" for i in range(64)
    ],
    "material": [f"What material is office {i:03d}'s badge made of? It is" for i in range(64)],
    "topic_shift": [
        f"Office {i:03d} issues a badge. The color of the office walls is" for i in range(64)
    ],
    "other_namespace": [
        f"The registry lists the color of the ID card for warehouse {i:03d} as"
        for i in range(64)
    ],
    "unknown": [f"What color is office {i + 200:03d}'s badge? It is" for i in range(64)],
}
