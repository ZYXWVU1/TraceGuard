import asyncio
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .data import PRODUCTS, Product

_STATIC = Path(__file__).with_name("static")


class CartAddition(BaseModel):
    product_id: str


class StockChange(CartAddition):
    in_stock: bool


class Configuration(BaseModel):
    fetch_delay_ms: int = Field(ge=0, le=10_000)


@dataclass
class ShopState:
    products: dict[str, Product] = field(default_factory=lambda: {p.id: p for p in PRODUCTS})
    cart: Counter[str] = field(default_factory=Counter)
    fetch_delay_ms: int = 180

    def product(self, product_id: str) -> Product:
        if product_id not in self.products:
            raise HTTPException(404, "Unknown product")
        return self.products[product_id]

    def snapshot(self) -> dict:
        rows = [
            {"product_id": key, "name": self.products[key].name,
             "unit_price": self.products[key].price, "quantity": quantity}
            for key, quantity in self.cart.items()
        ]
        return {
            "cart": rows, "cart_count": self.cart.total(),
            "cart_total": round(sum(row["unit_price"] * row["quantity"] for row in rows), 2),
            "out_of_stock_ids": sorted(p.id for p in self.products.values() if not p.in_stock),
        }


def create_app() -> FastAPI:
    app = FastAPI(title="PulseTech SPA")
    state = ShopState()
    app.mount("/static", StaticFiles(directory=_STATIC), name="static")

    @app.get("/", response_class=FileResponse)
    @app.get("/product/{product_id}", response_class=FileResponse)
    @app.get("/cart", response_class=FileResponse)
    async def shell(product_id: str | None = None):
        return FileResponse(_STATIC / "index.html")

    @app.get("/api/products")
    async def products(q: str = "", sort: str = ""):
        await asyncio.sleep(state.fetch_delay_ms / 1000)
        query = q.strip().casefold()
        matches = [p for p in state.products.values() if query in f"{p.name} {p.category}".casefold()]
        if sort in {"price_asc", "price_desc"}:
            matches.sort(key=lambda p: p.price, reverse=sort == "price_desc")
        return matches

    @app.get("/api/products/{product_id}")
    async def product(product_id: str):
        await asyncio.sleep(state.fetch_delay_ms / 1000)
        return state.product(product_id)

    @app.post("/api/cart/add")
    async def add_to_cart(addition: CartAddition):
        product = state.product(addition.product_id)
        if not product.in_stock:
            raise HTTPException(409, "Out of Stock")
        state.cart[product.id] += 1
        return state.snapshot()

    @app.post("/api/set-stock")
    async def set_stock(change: StockChange):
        product = state.product(change.product_id)
        state.products[product.id] = replace(product, in_stock=change.in_stock)
        return state.snapshot()

    @app.post("/api/config")
    async def configure(config: Configuration):
        state.fetch_delay_ms = config.fetch_delay_ms
        return config

    @app.post("/api/reset")
    async def reset():
        nonlocal state
        state = ShopState()
        return state.snapshot()

    @app.get("/api/state")
    async def read_state():
        return state.snapshot()

    return app


app = create_app()
