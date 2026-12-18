"""Rules frozen before the extra paraphrase families were inspected."""

THRESHOLD = 0.73
MARGIN = 0.05
ALIASES = {
    i: [
        f"What color is the badge for office {i:03d}?",
        f"Which colour is the ID card for office {i:03d}?",
    ]
    for i in range(64)
}
