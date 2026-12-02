import json
from collections.abc import Awaitable, Callable, Sequence
from urllib.parse import parse_qs, quote, urlsplit

from playwright.async_api import Page, Route

from traceguard.schemas.benchmark import ChaosConfig, ChaosProfile, ChaosType

_DOCUMENTS = "**/*"
_SCRIPT = r"""
document.addEventListener('DOMContentLoaded', () => {
  const configs = __CONFIGS__;
  const path = location.pathname;
  const params = new URLSearchParams(location.search);
  const cards = [...document.querySelectorAll('.product-card, article.listing')];
  for (const config of configs) {
    switch (config.chaos_type) {
      case 'locator_structural': {
        const search = document.getElementById('search-btn');
        const add = config.target_step_hint === 'add_to_cart'
          ? document.getElementById('add-to-cart-btn') : null;
        const button = search || add;
        if (!button) break;
        const heading = document.querySelector('main > h1, section.panel > h1');
        if (heading) {
          const container = document.createElement('div');
          heading.before(container);
          container.append(heading);
        }
        // Keep the broad 'button' selector from resolving to the relocated control.
        const placeholder = document.createElement('button');
        placeholder.type = 'button';
        placeholder.style.display = 'none';
        button.before(placeholder);
        const wrapper = document.createElement('div');
        const inner = document.createElement('span');
        inner.className = 'drift-wrap';
        wrapper.append(inner);
        button.before(wrapper);
        inner.append(button);
        button.id = 'mutated-btn-v2';
        button.className = 'drifted-primary-action';
        button.textContent = add ? 'Put in Bag' : 'Find Items';
        button.removeAttribute('aria-label');
        break;
      }
      case 'data_order': {
        if (path !== '/' || !(params.has('q') || params.has('sort'))) break;
        const price = card => Number(card.dataset.price ||
            card.textContent.match(/\$\s*([0-9]+(?:\.[0-9]{1,2})?)/)?.[1]);
        for (const parent of new Set(cards.map(card => card.parentElement))) {
          parent.append(...cards.filter(card => card.parentElement === parent)
                                .sort((a, b) => price(b) - price(a)));
        }
        break;
      }
      case 'modal_timing': {
        if (!path.startsWith('/product/') && !path.startsWith('/item/')) break;
        setTimeout(() => {
          const modal = document.createElement('div');
          modal.id = 'chaos-promo-modal';
          modal.setAttribute('role', 'dialog');
          modal.setAttribute('aria-label', 'Promotion');
          modal.style.cssText = 'position:fixed;inset:0;z-index:9999;background:rgba(0,0,0,0.6);' +
            'display:flex;align-items:center;justify-content:center;pointer-events:auto;';
          const close = document.createElement('button');
          close.type = 'button';
          close.id = 'chaos-close-modal';
          close.textContent = 'Close Promo';
          close.addEventListener('click', () => modal.remove());
          modal.append(close);
          document.body.append(modal);
        }, config.render_delay_ms);
        break;
      }
      case 'adversarial_decoy': {
        if (path !== '/' || !cards.length || !cards[0].matches('.product-card')) break;
        const decoy = document.createElement('article');
        decoy.className = 'product-card';
        Object.assign(decoy.dataset, {
          itemType: 'product_card', itemId: 'prod_decoy_99', title: config.decoy_title,
          category: 'cables', price: config.decoy_price.toFixed(2), rating: '4.9',
        });
        const title = document.createElement('h3');
        title.textContent = config.decoy_title;
        const price = document.createElement('span');
        price.className = 'price';
        price.textContent = '$' + decoy.dataset.price;
        const rating = document.createElement('span');
        rating.className = 'rating';
        rating.textContent = '4.9 / 5';
        const link = document.createElement('a');
        link.className = 'view-details-link';
        link.href = (params.get('q') || '').trim().toLowerCase() === 'mouse'
          ? '/product/prod_au_01' : '/product/prod_ms_01';
        link.textContent = 'View Details';
        decoy.append(title, price, rating, link);
        cards[0].parentElement.prepend(decoy);
        break;
      }
    }
  }
}, {once: true});
"""


class SemanticChaosMutator:
    """Page-scoped, composable drift for the local storefront testbeds."""

    def __init__(self) -> None:
        self._handlers: dict[Page, Callable[[Route], Awaitable[None]]] = {}

    async def attach(
        self, page: Page, config: ChaosConfig | ChaosProfile | Sequence[ChaosConfig],
    ) -> None:
        await self.detach(page)
        if isinstance(config, ChaosProfile):
            configs = config.configs
        else:
            configs = (config,) if isinstance(config, ChaosConfig) else tuple(config)
        enabled = {c.chaos_type: c for c in configs if c.chaos_type != ChaosType.NONE}
        if not enabled:
            return
        state = enabled.pop(ChaosType.STATE_DRIFT, None)
        payload = json.dumps([c.model_dump(mode="json") for c in enabled.values()])
        script = "<script>" + _SCRIPT.replace("__CONFIGS__", payload.replace("<", "\\u003c"))
        script += "</script>"
        intercept_count = 0

        async def handle(route: Route) -> None:
            nonlocal intercept_count
            request = route.request
            path = urlsplit(request.url).path
            if state and request.method == "POST" and path in {"/cart/add", "/basket/add"}:
                should_drop = not state.one_shot_state_drop or intercept_count == 0
                intercept_count += 1
                if should_drop:
                    referer_path = urlsplit(request.headers.get("referer", "")).path
                    prefix = "/product/" if path == "/cart/add" else "/item/"
                    product = parse_qs(request.post_data or "").get("product_id", [""])[0]
                    target = referer_path if referer_path.startswith(prefix) else (
                        prefix + quote(product, safe="")
                    )
                    await route.fulfill(status=303, headers={"location": f"{target}?added=1"})
                    return
            if (request.method == "GET" and request.is_navigation_request()
                    and ((path == "/" and enabled.keys() & {
                        ChaosType.LOCATOR_STRUCTURAL, ChaosType.DATA_ORDER, ChaosType.ADVERSARIAL_DECOY,
                    }) or (path.startswith(("/product/", "/item/")) and enabled.keys() & {
                        ChaosType.LOCATOR_STRUCTURAL, ChaosType.MODAL_TIMING,
                    }))):
                response = await route.fetch(max_redirects=0)
                try:
                    if response.ok and "text/html" in response.headers.get("content-type", ""):
                        html = (await response.text()).replace("</head>", script + "</head>", 1)
                        await route.fulfill(response=response, body=html)
                    else:
                        await route.fulfill(response=response)
                finally:
                    await response.dispose()
                return
            await route.fallback()

        await page.route(_DOCUMENTS, handle)
        self._handlers[page] = handle

    async def detach(self, page: Page) -> None:
        """Remove only this mutator's handlers. Subsequent navigations are clean."""
        if (handler := self._handlers.pop(page, None)) is not None and not page.is_closed():
            await page.unroute(_DOCUMENTS, handler)
