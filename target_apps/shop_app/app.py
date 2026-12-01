from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from .data import CATEGORIES, PRODUCTS, Product, ShopState

Category = Literal["all", "keyboards", "mice", "monitors", "audio"]
Sort = Literal["featured", "price_asc", "price_desc", "rating_desc"]
SORT_OPTIONS = {
    "featured": "Featured",
    "price_asc": "Price: Low to High",
    "price_desc": "Price: High to Low",
    "rating_desc": "Top Rated",
}
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")


def _product(product_id: str) -> Product:
    product = PRODUCTS.get(product_id)
    if product is None:
        raise HTTPException(404, "Product not found")
    return product


def create_app() -> FastAPI:
    app = FastAPI(title="ByteMart")
    state = ShopState()

    def render(request: Request, template: str, **context: object) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request, name=template, context={"cart_count": state.cart_count, **context},
        )

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request, q: str = "", category: Category = "all",
                    sort: Sort = "featured"):
        query = q.strip().casefold()
        products = [
            p for p in PRODUCTS.values()
            if (category == "all" or p.category == category)
            and any(query in text.casefold() for text in (p.name, p.category, p.description))
        ]
        if sort in {"price_asc", "price_desc"}:
            products.sort(key=lambda p: p.price, reverse=sort == "price_desc")
        elif sort == "rating_desc":
            products.sort(key=lambda p: p.rating, reverse=True)
        return render(
            request, "index.html", products=products, q=q, category=category,
            categories=CATEGORIES, sort=sort, sort_options=SORT_OPTIONS,
        )

    @app.get("/product/{product_id}", response_class=HTMLResponse)
    async def product_detail(request: Request, product_id: str, added: bool = False):
        return render(request, "product.html", p=_product(product_id), added=added)

    @app.post("/cart/add")
    async def add_to_cart(product_id: Annotated[str, Form()],
                          quantity: Annotated[int, Form(ge=1)] = 1):
        state.add_to_cart(_product(product_id), quantity)
        return RedirectResponse(f"/product/{product_id}?added=1", status_code=303)

    @app.get("/cart", response_class=HTMLResponse)
    async def cart(request: Request):
        return render(request, "cart.html", cart=state.cart, cart_total=state.cart_total)

    @app.post("/cart/remove")
    async def remove_from_cart(product_id: Annotated[str, Form()]):
        state.remove_from_cart(product_id)
        return RedirectResponse("/cart", status_code=303)

    @app.get("/checkout", response_class=HTMLResponse)
    async def checkout(request: Request):
        return render(request, "checkout.html", cart=state.cart, cart_total=state.cart_total)

    @app.post("/checkout")
    async def place_order(customer_name: Annotated[str, Form(min_length=1)],
                          shipping_address: Annotated[str, Form(min_length=1)]):
        if not state.cart:
            raise HTTPException(400, "The cart is empty")
        order = state.place_order(customer_name, shipping_address)
        return RedirectResponse(f"/order/{order.id}", status_code=303)

    @app.get("/order/{order_id}", response_class=HTMLResponse)
    async def order_confirm(request: Request, order_id: str):
        order = state.orders.get(order_id)
        if order is None:
            raise HTTPException(404, "Order not found")
        return render(request, "order_confirm.html", order=order)

    @app.post("/api/reset")
    async def reset():
        state.reset()
        return {"status": "ok"}

    @app.get("/api/state")
    async def api_state():
        return jsonable_encoder({
            "cart": state.cart,
            "cart_count": state.cart_count,
            "cart_total": state.cart_total,
            "orders": list(state.orders.values()),
        }, custom_encoder={Decimal: float})

    return app


app = create_app()
