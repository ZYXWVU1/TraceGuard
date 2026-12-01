from dataclasses import dataclass, field
from decimal import Decimal


@dataclass(frozen=True)
class Product:
    id: str
    name: str
    category: str
    price: Decimal
    rating: float
    description: str


CATEGORIES = ("keyboards", "mice", "monitors", "audio")
_CATALOG = (
    ("kb", "keyboards", (
        ("Budget Compact Mechanical Keyboard", "49.99", 4.3, "Compact wired mechanical keyboard."),
        ("Tactile Tenkeyless Keyboard", "79.99", 4.5, "Tactile switches and a detachable cable."),
        ("Studio Wireless Keyboard", "129.99", 4.7, "Quiet switches with multi-device wireless."),
        ("Aluminum Pro Keyboard", "189.99", 4.8, "Machined aluminum and hot-swappable switches."),
    )),
    ("ms", "mice", (
        ("Essential Wired Gaming Mouse", "24.99", 4.2, "A lightweight mouse with six buttons."),
        ("Precision Travel Mouse", "49.99", 4.4, "A portable wireless mouse for travel."),
        ("Ergonomic Vertical Mouse", "89.99", 4.6, "An upright grip and a quiet scroll wheel."),
        ("Pro Wireless Gaming Mouse", "149.99", 4.8, "A high polling rate and wireless charging."),
    )),
    ("mn", "monitors", (
        ("24-inch IPS Office Monitor", "179.99", 4.4, "A full HD display with an adjustable stand."),
        ("27-inch QHD Work Monitor", "269.99", 4.5, "A QHD panel with a narrow bezel."),
        ("27-inch Gaming Monitor", "399.99", 4.7, "A high-refresh display with adaptive sync."),
        ("32-inch 4K Studio Monitor", "599.99", 4.9, "A color-calibrated 4K display with USB-C."),
    )),
    ("au", "audio", (
        ("Studio Over-Ear Headphones", "34.99", 4.1, "Wired headphones with padded ear cups."),
        ("Desktop Stereo Speakers", "79.99", 4.4, "Compact stereo speakers for a desk."),
        ("USB Condenser Microphone", "159.99", 4.6, "A cardioid microphone for voice recording."),
        ("Wireless Noise-Canceling Headphones", "299.99", 4.8, "Wireless over-ear headphones."),
    )),
)
PRODUCTS = {
    (product_id := f"prod_{prefix}_{index:02d}"): Product(
        product_id, name, category, Decimal(price), rating, description
    )
    for prefix, category, entries in _CATALOG
    for index, (name, price, rating, description) in enumerate(entries, start=1)
}


@dataclass(frozen=True)
class CartItem:
    product_id: str
    name: str
    unit_price: Decimal
    quantity: int

    @property
    def line_total(self) -> Decimal:
        return self.unit_price * self.quantity


@dataclass(frozen=True)
class Order:
    id: str
    customer_name: str
    shipping_address: str
    items: tuple[CartItem, ...]
    total: Decimal


@dataclass
class ShopState:
    cart: list[CartItem] = field(default_factory=list)
    orders: dict[str, Order] = field(default_factory=dict)
    next_order_num: int = 1

    @property
    def cart_count(self) -> int:
        return sum(item.quantity for item in self.cart)

    @property
    def cart_total(self) -> Decimal:
        return sum((item.line_total for item in self.cart), Decimal("0.00"))

    def add_to_cart(self, product: Product, quantity: int) -> None:
        for index, item in enumerate(self.cart):
            if item.product_id == product.id:
                self.cart[index] = CartItem(
                    product.id, product.name, product.price, item.quantity + quantity
                )
                return
        self.cart.append(CartItem(product.id, product.name, product.price, quantity))

    def remove_from_cart(self, product_id: str) -> None:
        self.cart[:] = [item for item in self.cart if item.product_id != product_id]

    def place_order(self, customer_name: str, shipping_address: str) -> Order:
        order = Order(
            f"ORD-{self.next_order_num:04d}", customer_name, shipping_address,
            tuple(self.cart), self.cart_total,
        )
        self.orders[order.id] = order
        self.next_order_num += 1
        self.cart.clear()
        return order

    def reset(self) -> None:
        self.cart.clear()
        self.orders.clear()
        self.next_order_num = 1
