() => {
  const width = window.innerWidth;
  const height = window.innerHeight;
  const interactiveSelector = [
    'a[href]', 'button', 'input:not([type="hidden"])', 'select', 'textarea',
    '[role="button"]', '[role="link"]', '[role="textbox"]', '[role="combobox"]',
    '[tabindex]:not([tabindex="-1"])',
  ].join(', ');
  const headingSelector = 'h1, h2, h3, h4, h5, h6, [role="heading"]';
  /* ITEM_IDENTITY */
  const clean = (text, limit) => {
    const trimmed = (text || '').replace(/\s+/g, ' ').trim();
    if (limit === undefined || trimmed.length <= limit) return trimmed;
    return Array.from(trimmed).slice(0, limit).join('');
  };
  const textOf = (el) => el?.innerText ?? el?.textContent ?? '';
  const inViewport = (rect, minSize) =>
    rect.width > minSize && rect.height > minSize &&
    rect.bottom > 0 && rect.right > 0 && rect.top < height && rect.left < width;
  const isVisible = (el, rect = el.getBoundingClientRect(), minSize = 0) => {
    if (!inViewport(rect, minSize)) return false;
    const style = getComputedStyle(el);
    if (style.visibility === 'hidden' || style.visibility === 'collapse') return false;
    return el.checkVisibility({
      opacityProperty: true, visibilityProperty: true, contentVisibilityAuto: true,
    });
  };
  const visibleEntries = (selector, minSize) => Array.from(document.querySelectorAll(selector))
    .map((el) => ({ el, rect: el.getBoundingClientRect() }))
    .filter(({ el, rect }) => isVisible(el, rect, minSize))
    .sort((a, b) => Math.floor(a.rect.top / 10) - Math.floor(b.rect.top / 10) ||
      a.rect.left - b.rect.left);

  const siblingIndex = (el) => {
    let index = 1;
    for (let sibling = el.previousElementSibling; sibling;
         sibling = sibling.previousElementSibling) {
      if (sibling.localName === el.localName && sibling.namespaceURI === el.namespaceURI) index++;
    }
    return index;
  };
  const selectorFor = (el) => {
    const tag = CSS.escape(el.localName);
    const unique = (selector) => {
      const matches = document.querySelectorAll(selector);
      return matches.length === 1 && matches[0] === el;
    };
    const candidates = [tag];
    if (el.id) candidates.push('#' + CSS.escape(el.id));
    for (const name of ['data-testid', 'name', 'href', 'aria-label']) {
      const value = el.getAttribute(name);
      if (value) candidates.push('[' + name + '=' + CSS.escape(value) + ']');
    }
    const classes = Array.from(el.classList, (name) => '.' + CSS.escape(name));
    for (const name of classes) candidates.push(name, tag + name);
    if (classes.length > 1) candidates.push(classes.join(''), tag + classes.join(''));
    candidates.sort((a, b) => a.length - b.length);
    let shortest = candidates.find(unique);
    let path = '';
    for (let node = el; node; node = node.parentElement) {
      const prefix = CSS.escape(node.localName);
      const part = prefix + ':nth-of-type(' + siblingIndex(node) + ')';
      for (const head of [node.id && '#' + CSS.escape(node.id), prefix, part].filter(Boolean)) {
        const candidate = head + path;
        if ((!shortest || candidate.length < shortest.length) && unique(candidate)) {
          shortest = candidate;
        }
      }
      if (!node.parentElement) return shortest || part + path;
      path = ' > ' + part + path;
      if (shortest && path.length >= shortest.length) return shortest;
    }
    return shortest;
  };
  const xpathFor = (el) => {
    const segments = [];
    for (let node = el; node; node = node.parentElement) {
      const tag = node.namespaceURI === 'http://www.w3.org/1999/xhtml'
        ? node.localName : `*[local-name()="${node.localName}"]`;
      segments.push(tag + '[' + siblingIndex(node) + ']');
    }
    return '/' + segments.reverse().join('/');
  };
  const roleFor = (el) => {
    const role = el.getAttribute('role');
    if (role) return role.split(/\s+/)[0];
    switch (el.localName) {
      case 'a': return el.hasAttribute('href') ? 'link' : null;
      case 'button': return 'button';
      case 'select': return el.multiple || el.size > 1 ? 'listbox' : 'combobox';
      case 'textarea': return 'textbox';
      case 'input':
        if (el.hasAttribute('list')) return 'combobox';
        return ({
          button: 'button', submit: 'button', reset: 'button', image: 'button',
          checkbox: 'checkbox', radio: 'radio', range: 'slider', number: 'spinbutton',
          search: 'searchbox', text: 'textbox', email: 'textbox', tel: 'textbox',
          url: 'textbox',
        })[el.type] || null;
      default: return el.matches(headingSelector) ? 'heading' : null;
    }
  };
  const titleOf = (el) => {
    const heading = el.querySelector('h1, h2, h3, h4');
    const fallback = el.querySelector('a strong, strong a, strong') || el.querySelector('a');
    return el.getAttribute('data-title') || (heading && textOf(heading)) ||
      (fallback && textOf(fallback)) || '';
  };
  const anchorDistance = (rect, anchor) => {
    const other = anchor.getBoundingClientRect();
    return Math.round(Math.hypot(
      Math.max(rect.left - other.right, other.left - rect.right, 0),
      Math.max(rect.top - other.bottom, other.top - rect.bottom, 0)
    ));
  };
  const anchorsFor = (el, rect, item) => {
    const anchors = [];
    const add = (relation, text, distance_px = null) => {
      const anchor_text = clean(text, 80);
      if (anchor_text) anchors.push({ relation, anchor_text, distance_px });
    };
    if (el.id) {
      const label = document.querySelector('label[for=' + CSS.escape(el.id) + ']');
      if (label) add('label_for', textOf(label), anchorDistance(rect, label));
    }
    for (let ancestor = el.parentElement; ancestor; ancestor = ancestor.parentElement) {
      const heading = ancestor.matches(headingSelector) ? ancestor
        : Array.from(ancestor.children).find((child) => child.matches(headingSelector));
      if (heading && heading !== el && isVisible(heading)) {
        add('parent_heading', textOf(heading), anchorDistance(rect, heading));
        break;
      }
    }
    if (item) add('item_container', titleOf(item));
    for (let sibling = el.previousElementSibling; sibling; sibling = sibling.previousElementSibling) {
      if (!isVisible(sibling) || !textOf(sibling).trim()) continue;
      const distance = anchorDistance(rect, sibling);
      if (distance <= 150) {
        add('near_text', textOf(sibling), distance);
        break;
      }
    }
    return anchors.slice(0, 3);
  };

  const hasStructuredMarkup = !!document.querySelector('[data-item-type]');
  const genericEntries = hasStructuredMarkup ? [] : visibleEntries(genericItemSelector)
    .filter(({ el }) => priceOf(el) && titleOf(el));

  const entries = visibleEntries(interactiveSelector, 1);
  const interactive_elements = entries.map(({ el, rect }, index) => {
    const attr = (name) => el.getAttribute(name);
    const item = itemContainerFor(el);
    const tag = el.localName;
    const control = ['input', 'textarea', 'select'].includes(tag);
    const text = control
      ? (el.type === 'password' ? '' : el.value) || el.placeholder || ''
      : textOf(el);
    return {
      som_id: index + 1, tag, role: roleFor(el), aria_label: attr('aria-label'),
      name_attr: attr('name'), id_attr: attr('id'), data_testid: attr('data-testid'),
      data_side_effect: attr('data-side-effect'), classes: Array.from(el.classList),
      text: clean(text, 120), input_type: tag === 'input' ? el.type : null, href: attr('href'),
      css_selector: selectorFor(el), xpath: xpathFor(el),
      bbox: { x: rect.x, y: rect.y, width: rect.width, height: rect.height },
      is_visible: true,
      is_enabled: !el.disabled && !el.matches(':disabled') &&
        !el.closest('[aria-disabled="true"], [inert]'),
      parent_item_id: parentItemId(item),
      relative_anchors: anchorsFor(el, rect, item),
    };
  });

  const number = (value, parser = Number.parseFloat) => {
    const parsed = parser(value, 10);
    return Number.isFinite(parsed) ? parsed : null;
  };
  const promoted = new Set(['item-type', 'item-id', 'title', 'category', 'price', 'rating', 'quantity']);
  const itemEntries = hasStructuredMarkup ? visibleEntries('[data-item-type]') : genericEntries;
  const multipleGenericCards = genericEntries.filter(({ el }) =>
    !el.matches('section.item-detail, tr.basket-row')).length > 1;
  const structured_items = itemEntries.map(({ el }, index) => {
    const data = (name) => el.getAttribute('data-' + name);
    const rawPrice = priceOf(el);
    const stockText = [textOf(el), ...Array.from(
      el.querySelectorAll('.stock-badge, .stock-alert, [itemprop="availability"]'), textOf,
    )].join(' ');
    const addControlDisabled = Array.from(el.querySelectorAll('button, [role="button"]'))
      .some(control => /\badd to (?:cart|basket)\b/i.test(textOf(control)) &&
        (control.matches(':disabled') || control.getAttribute('aria-disabled') === 'true'));
    const inStock = /\bout of stock\b|\bsold out\b/i.test(stockText) || addControlDisabled
      ? false : /\bin stock\b/i.test(stockText) ? true : null;
    const rawRating = hasStructuredMarkup ? null
      : textOf(el).match(/([0-9]\.[0-9])\s*(?:\/\s*5|stars?)/i)?.[1];
    const genericType = el.matches('section.item-detail') ? 'product_detail'
      : el.matches('tr.basket-row') ? 'cart_item'
      : multipleGenericCards || el.matches('.item-card, .listing, .product-card, .catalog-item')
        ? 'product_card' : 'generic_card';
    const attributes = Object.fromEntries(Array.from(el.attributes)
      .filter(({ name }) => name.startsWith('data-') && !promoted.has(name.slice(5)))
      .map(({ name, value }) => [name.slice(5), value]));
    return {
      item_id: data('item-id') || (!hasStructuredMarkup && genericItemId(el)) || 'item_' + index,
      item_type: data('item-type') || genericType, title: clean(titleOf(el)),
      category: data('category') || clean(textOf(el.querySelector('[itemprop="category"]'))) || null,
      price: number(data('price')) ?? number(rawPrice),
      rating: number(data('rating')) ?? number(rawRating), quantity: number(data('quantity'), Number.parseInt),
      in_stock: inStock, position_index: index, attributes,
      associated_som_ids: entries.flatMap(({ el: control }, somIndex) =>
        el.contains(control) ? [somIndex + 1] : []),
    };
  });

  const landmarkTexts = new Map();
  for (const { el } of visibleEntries('[data-landmark]')) {
    landmarkTexts.set(el.getAttribute('data-landmark'), clean(textOf(el)));
  }
  const heading = Array.from(document.querySelectorAll('h1')).find((el) => isVisible(el));
  if (heading) landmarkTexts.set('h1', clean(textOf(heading)));
  for (const { el } of visibleEntries('[role="status"], [role="alert"]')) {
    const role = el.getAttribute('role');
    const genericToast = !document.querySelector('[data-landmark]') &&
      (role === 'status' || /toast|alert|notice/i.test(el.className));
    let key = genericToast ? 'toast' : role;
    for (let index = 2; landmarkTexts.has(key); index++) key = role + '_' + index;
    landmarkTexts.set(key, clean(textOf(el)));
    if (genericToast && !landmarkTexts.has(role)) landmarkTexts.set(role, clean(textOf(el)));
  }
  const numericLandmarks = new Map();
  for (const { el } of visibleEntries('[data-numeric-landmark]')) {
    const value = number(textOf(el).replace(/[$,]/g, '').trim());
    if (value !== null) numericLandmarks.set(el.getAttribute('data-numeric-landmark'), value);
  }

  if (!document.querySelector('[data-numeric-landmark]')) {
    const count = visibleEntries('nav a, header a, nav .badge, header .badge')
      .map(({ el }) => clean(textOf(el)).match(/(?:cart|basket|bag)\s*\(\s*(\d+)\s*\)/i)?.[1])
      .find(value => value !== undefined);
    if (count !== undefined) numericLandmarks.set('cart_count', Number(count));
  }

  const tokens = new Set();
  const walker = document.createTreeWalker(document.body || document.documentElement, NodeFilter.SHOW_TEXT);
  const range = document.createRange();
  while (tokens.size < 200 && walker.nextNode()) {
    const node = walker.currentNode;
    const text = clean(node.textContent);
    if (!text || !isVisible(node.parentElement)) continue;
    range.selectNodeContents(node);
    if (inViewport(range.getBoundingClientRect(), 0)) tokens.add(text);
  }
  return {
    url: location.href, title: document.title, viewport_width: width, viewport_height: height,
    interactive_elements, structured_items, landmark_texts: Object.fromEntries(landmarkTexts),
    numeric_landmarks: Object.fromEntries(numericLandmarks), visible_text_tokens: Array.from(tokens),
  };
}
