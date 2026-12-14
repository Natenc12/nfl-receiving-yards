"""A deliberately small example that uses the study's real decision functions."""

from .decisions import History, Offer, decide, direct

# Fictional (forecast, actual) pairs. Small enough to check with pencil and paper.
EXAMPLE = [
    (23, 20),
    (27, 31),
    (32, 48),
    (36, 12),
    (43, 28),
    (50, 44),
    (52, 64),
    (57, 53),
    (65, 38),
    (71, 80),
    (74, 91),
    (90, 75),
]


def demo(line=49.5, prediction=51.0):
    offer = Offer(line, -110, -110)
    samples = History(EXAMPLE).samples(prediction, k=4)
    print("Synthetic example  /  12 fictional games")
    print(f"Forecast {prediction:g} yards  ·  Line {line:g}  ·  Both sides −110")
    print(f"Break-even chance {float(offer.break_even('over')):.2%} on each side\n")
    print(f"Following the forecast alone   {direct(prediction, line).upper()}\n")
    print(f"{'Method':<20} {'P(over)':>8} {'P(under)':>9} {'Primary':>9} {'Strict':>8}")
    for method, label in (("neighbors", "Nearby outcomes"), ("thirds", "Errors in thirds")):
        result = decide(samples[method], offer)
        p = result["p_over"]
        print(f"{label:<20} {p:>8.1%} {1 - p:>9.1%} {result['primary']:>9} {result['strict']:>8}")
    print("\nPrimary chooses the higher positive expected return or passes.")
    print("Strict requires more than five extra percentage points above break-even.")
