from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from .data import ITEMS, Item

templates = Jinja2Templates(directory=Path(__file__).parent / "templates")


def create_app() -> FastAPI:
    app = FastAPI(title="DeskDepot")
    basket: Counter[str] = Counter()

    def item_by_id(product_id: str) -> Item:
        if product_id not in ITEMS:
            raise HTTPException(404, "Item not found")
        return ITEMS[product_id]

    def render(request: Request, name: str, **context: object) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request, name=name, context={"basket_count": basket.total(), **context},
        )

    @app.get("/", response_class=HTMLResponse)
    async def catalog(request: Request, q: str = "", order: Literal["default", "price"] = "default"):
        query = q.strip().casefold()
        items = [item for item in ITEMS.values()
                 if query in item.name.casefold() or query in item.category]
        if order == "price":
            items.sort(key=lambda item: item.price)
        return render(request, "catalog.html", items=items, q=q, order=order)

    @app.get("/item/{product_id}", response_class=HTMLResponse)
    async def item(request: Request, product_id: str, added: bool = False):
        return render(request, "item.html", item=item_by_id(product_id), added=added)

    @app.post("/basket/add")
    async def add_to_basket(product_id: Annotated[str, Form()]):
        basket[item_by_id(product_id).id] += 1
        return RedirectResponse(f"/item/{product_id}?added=1", status_code=303)

    @app.get("/basket", response_class=HTMLResponse)
    async def view_basket(request: Request):
        return render(request, "basket.html", rows=[(ITEMS[k], qty) for k, qty in basket.items()])

    @app.post("/api/reset")
    async def reset():
        basket.clear()
        return {"status": "ok"}

    @app.get("/api/state")
    async def state():
        return {
            "cart_count": basket.total(),
            "cart_total": float(sum(ITEMS[k].price * qty for k, qty in basket.items())),
            "cart": [
                {"product_id": k, "name": ITEMS[k].name,
                 "unit_price": float(ITEMS[k].price), "quantity": qty}
                for k, qty in basket.items()
            ],
        }

    return app


app = create_app()
