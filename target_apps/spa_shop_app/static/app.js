"use strict";

const view = document.querySelector("#view");
const search = document.querySelector("#search-form");
const cartLink = document.querySelector("#cart-link");
let catalogUrl = "/";
let generation = 0;

function element(tag, text, attributes = {}) {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    return node;
}

function loading() {
    return element("div", "Loading...", {class: "loading-skeleton", "aria-busy": "true"});
}

async function request(path, options) {
    const response = await fetch(path, options);
    if (!response.ok) throw Object.assign(new Error(response.statusText), {status: response.status});
    return response.json();
}

function updateCart(state) {
    cartLink.textContent = `Cart (${state.cart_count})`;
}

function productContent(product, detail = false) {
    const container = element(detail ? "section" : "article", "", {
        class: detail ? "item-detail" : "listing",
    });
    const stockClass = product.in_stock ? "stock-badge" : detail
        ? "stock-alert" : "stock-badge out-of-stock";
    container.append(
        element(detail ? "h1" : "h3", product.name),
        element("p", `$${product.price.toFixed(2)}`, {class: "price"}),
        element("p", product.category, {itemprop: "category"}),
        element(detail && !product.in_stock ? "div" : "span",
            product.in_stock ? "In Stock" : "Out of Stock", {class: stockClass}),
    );
    return container;
}

function renderCatalog(products) {
    const listings = element("div", "", {class: "listings"});
    for (const product of products) {
        const card = productContent(product);
        card.append(element("a", "View Details", {href: `/product/${product.id}`}));
        listings.append(card);
    }
    view.replaceChildren(element("h1", "Catalog"), listings);
    if (!products.length) view.append(element("p", "No products match your search."));
}

function renderProduct(product, added = false) {
    const detail = productContent(product, true);
    detail.id = product.id;
    const add = element("button", "Add to Cart", {id: "add-to-cart-btn", type: "button"});
    add.disabled = !product.in_stock;
    add.addEventListener("click", () => addToCart(product));
    detail.append(document.createElement("p"), add, document.createElement("p"),
        element("a", "Back to Catalog", {href: "/", id: "back-to-catalog-link"}));
    view.replaceChildren(detail);
    if (added) view.append(element("div", "Added to cart!", {role: "status", class: "toast"}));
}

function renderCart(state) {
    const rows = state.cart.map(item => element("li",
        `${item.name} × ${item.quantity} — $${item.unit_price.toFixed(2)}`));
    const list = element("ul");
    list.append(...rows);
    view.replaceChildren(element("h1", "Cart"), list,
        element("p", `Total $${state.cart_total.toFixed(2)}`));
}

function showError(error) {
    view.replaceChildren(element("p", `Could not load the store: ${error.message}`, {role: "alert"}));
}

async function addToCart(product) {
    const current = ++generation;
    view.replaceChildren(loading());
    try {
        const state = await request("/api/cart/add", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({product_id: product.id}),
        });
        if (current !== generation) return;
        updateCart(state);
        renderProduct(product, true);
    } catch (error) {
        if (current !== generation) return;
        if (error.status === 409) await render();
        else showError(error);
    }
}

async function render() {
    const current = ++generation;
    const {pathname, search: query} = location;
    view.replaceChildren(loading());
    search.hidden = pathname !== "/";
    search.style.display = search.hidden ? "none" : "";
    if (pathname === "/") {
        catalogUrl = pathname + query;
        const params = new URLSearchParams(query);
        search.elements.q.value = params.get("q") || "";
        search.elements.sort.value = params.get("sort") || "";
    }
    try {
        const endpoint = pathname === "/" ? "/api/products" + query
            : pathname.startsWith("/product/") ? "/api/products/" + pathname.split("/").at(-1)
            : null;
        const [state, products] = await Promise.all([
            request("/api/state"), endpoint && request(endpoint),
        ]);
        if (current !== generation) return;
        updateCart(state);
        if (pathname === "/") renderCatalog(products);
        else if (endpoint) renderProduct(products);
        else renderCart(state);
    } catch (error) {
        if (current === generation) showError(error);
    }
}

function navigate(url) {
    history.pushState(null, "", url);
    return render();
}

search.addEventListener("submit", event => {
    event.preventDefault();
    navigate("/?" + new URLSearchParams(new FormData(search)));
});

document.addEventListener("click", event => {
    const link = event.target.closest("a[href]");
    if (!link || event.defaultPrevented || event.button !== 0 || event.metaKey ||
        event.ctrlKey || event.shiftKey || event.altKey || link.origin !== location.origin) return;
    event.preventDefault();
    navigate(link.id === "back-to-catalog-link" ? catalogUrl : link.href);
});
window.addEventListener("popstate", render);
render();
