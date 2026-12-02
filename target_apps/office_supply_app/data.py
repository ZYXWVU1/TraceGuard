from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class Item:
    id: str
    name: str
    category: str
    price: Decimal
    rating: float


_INVENTORY = {
    "pen": ("pens", (
        ("Everyday Ballpoint Pens", "6.99", 4.1),
        ("Fine Gel Pens", "10.49", 4.5),
        ("Color Marker Pens", "15.00", 4.4),
        ("Executive Fountain Pens", "35.00", 4.8),
    )),
    "chair": ("chairs", (
        ("Metro Task Chairs", "89.00", 4.2),
        ("Cove Mesh Chairs", "125.00", 4.6),
        ("Summit Drafting Chairs", "179.00", 4.7),
        ("Apex Executive Chairs", "249.00", 4.9),
    )),
    "desk": ("desks", (
        ("Cedar Writing Desks", "149.00", 4.3),
        ("Studio Corner Desks", "209.00", 4.6),
        ("Birch Standing Desks", "339.00", 4.7),
        ("Atlas Workstation Desks", "499.00", 4.8),
    )),
}

ITEMS = {
    (item_id := f"off_{prefix}_{number:02d}"): Item(
        item_id, name, category, Decimal(price), rating,
    )
    for prefix, (category, products) in _INVENTORY.items()
    for number, (name, price, rating) in enumerate(products, 1)
}
