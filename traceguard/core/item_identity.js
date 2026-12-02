const genericItemSelector =
  'article, .item-card, .listing, .product-card, .catalog-item, section.item-detail, tr.basket-row';
const priceOf = (el) =>
  (el.innerText ?? el.textContent ?? '').match(/\$\s*([0-9]+(?:\.[0-9]{1,2})?)/)?.[1];
const genericItemId = (el) => {
  if (el.id) return el.id;
  const href = el.querySelector('a[href]:not([hidden]):not([href^="#"]):not([href^="?"])')
    ?.getAttribute('href');
  if (!href || !URL.canParse(href, document.baseURI)) return null;
  const url = new URL(href, document.baseURI);
  if (!['http:', 'https:'].includes(url.protocol)) return null;
  return url.pathname.split('/').filter(Boolean).at(-1) || null;
};
const itemContainerFor = (el) => {
  const custom = el.closest('[data-item-id]');
  if (custom || document.querySelector('[data-item-type]')) return custom;
  for (let node = el; node; node = node.parentElement) {
    if (node.matches(genericItemSelector) && priceOf(node)) return node;
  }
  return null;
};
const parentItemId = (item) =>
  item ? item.getAttribute('data-item-id') || genericItemId(item) : null;
