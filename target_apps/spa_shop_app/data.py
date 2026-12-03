from dataclasses import dataclass


@dataclass(frozen=True)
class Product:
    id: str
    name: str
    category: str
    price: float
    in_stock: bool = True


PRODUCTS = (
    Product("spa_kb_01", "Pulse Compact Keyboard", "keyboards", 44.99),
    Product("spa_kb_02", "Pulse Mechanical Keyboard", "keyboards", 74.99),
    Product("spa_kb_03", "Pulse Wireless Keyboard", "keyboards", 99.99),
    Product("spa_kb_04", "Pulse Studio Keyboard", "keyboards", 139.99),
    Product("spa_ms_01", "Pulse Travel Mouse", "mice", 19.99),
    Product("spa_ms_02", "Pulse Ergonomic Mouse", "mice", 49.99),
    Product("spa_ms_03", "Pulse Wireless Mouse", "mice", 64.99),
    Product("spa_ms_04", "Pulse Precision Mouse", "mice", 89.99),
    Product("spa_mn_01", "Pulse 24-inch Monitor", "monitors", 169.99),
    Product("spa_mn_02", "Pulse 27-inch Monitor", "monitors", 229.99),
    Product("spa_mn_03", "Pulse 32-inch Monitor", "monitors", 319.99),
    Product("spa_mn_04", "Pulse Ultrawide Monitor", "monitors", 449.99),
)
