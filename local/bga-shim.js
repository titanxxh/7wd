(() => {
  const moduleRegistry = new Map();
  const subscriptions = new Map();
  const eventHandles = [];
  let currentModuleUrl = null;

  function node(value) {
    return typeof value === 'string' ? document.getElementById(value) : value;
  }

  function classes(value) {
    return String(value).replace(/^\./, '').split(/\s+/).filter(Boolean);
  }

  function normalizeSelector(selector) {
    return String(selector)
      .replace(/#(\d[\w-]*)/g, (_match, id) => `#${CSS.escape(id)}`)
      .replace(/\[([^\]=\s]+)=\]/g, '[$1=""]')
      .replace(/\[([^\]=\s]+)=(-?\d+)\]/g, '[$1="$2"]');
  }

  function handlerFor(context, method) {
    if (method === undefined) {
      return context;
    }
    const handler = typeof method === 'string' ? context[method] : method;
    return handler.bind(context);
  }

  function decorate(list) {
    list.addClass = value => {
      list.forEach(item => item.classList.add(...classes(value)));
      return list;
    };
    list.removeClass = value => {
      list.forEach(item => item.classList.remove(...classes(value)));
      return list;
    };
    list.toggleClass = (value, force) => {
      list.forEach(item => item.classList.toggle(classes(value)[0], force));
      return list;
    };
    list.style = (property, value) => {
      list.forEach(item => dojo.style(item, property, value));
      return list;
    };
    list.attr = (name, value) => {
      if (value === undefined) {
        return list[0] ? dojo.attr(list[0], name) : undefined;
      }
      list.forEach(item => dojo.attr(item, name, value));
      return list;
    };
    list.empty = () => {
      list.forEach(item => item.replaceChildren());
      return list;
    };
    list.closest = selector => decorate(Array.from(new Set(list.map(item => item.closest?.(normalizeSelector(selector))).filter(Boolean))));
    list.on = (descriptor, callback) => {
      const delegated = String(descriptor).match(/^(.*):(click|change|input|mouseover|mouseout|mouseenter|mouseleave|mousedown|mouseup|keydown|keyup)$/);
      const handles = list.map(item => {
        if (!delegated) {
          return dojo.connect(item, descriptor, callback);
        }
        const selector = normalizeSelector(delegated[1].split(',')
          .map(part => part.trim().replace(new RegExp(`:${delegated[2]}$`), ''))
          .join(','));
        const listener = event => {
          const matched = event.target.closest?.(selector);
          if (matched && (item === document || item.contains(matched))) {
            callback.call(matched, event);
          }
        };
        return dojo.connect(item, delegated[2], listener);
      });
      return { remove: () => handles.forEach(dojo.disconnect) };
    };
    return list;
  }

  function query(selector, root = document) {
    if (typeof selector !== 'string') {
      return decorate(selector ? [selector] : []);
    }
    const queryRoot = node(root) || document;
    const normalizedSelector = normalizeSelector(selector);
    const normalized = normalizedSelector.trim().startsWith('>') ? `:scope ${normalizedSelector}` : normalizedSelector;
    return decorate(Array.from(queryRoot.querySelectorAll(normalized)));
  }

  function htmlNode(html) {
    const template = document.createElement('template');
    template.innerHTML = html.trim();
    return template.content.firstElementChild || template.content.firstChild;
  }

  function fire(animation, name, argument) {
    const configured = animation.config?.[name];
    if (typeof configured === 'function') {
      configured.call(animation, argument);
    }
    for (const callback of animation.__dojoEvents[name] || []) {
      callback(argument);
    }
  }

  function animation(config = {}, run = null) {
    return {
      config,
      node: node(config.node),
      __dojoEvents: {},
      play() {
        fire(this, 'beforeBegin', this.node);
        fire(this, 'onPlay', this.node);
        const values = run?.(this) || {};
        fire(this, 'onAnimate', values);
        fire(this, 'onEnd', this.node);
        return this;
      },
      stop() {},
    };
  }

  function groupAnimation(animations, chained) {
    return animation({}, () => {
      if (chained) {
        for (const item of animations) item?.play?.();
      } else {
        animations.forEach(item => item?.play?.());
      }
      return {};
    });
  }

  const dojo = {
    fx: {
      easing: { linear: value => value },
      combine: animations => groupAnimation(animations, false),
      chain: animations => groupAnimation(animations, true),
    },
    string: {
      substitute(template, data = {}) {
        return String(template).replace(/\$\{([^}]+)\}/g, (_match, key) => {
          const value = key.split('.').reduce((result, part) => result == null ? '' : result[part], data);
          return value == null ? '' : value;
        });
      },
    },
    query,
    hitch(context, method, ...leading) {
      return (...args) => handlerFor(context, method)(...leading, ...args);
    },
    place(content, reference, position = 'last') {
      const target = node(reference);
      if (!target) return null;
      const element = typeof content === 'string'
        ? document.getElementById(content) || (content.trim().startsWith('<') ? htmlNode(content) : document.createTextNode(content))
        : content;
      if (position === 'before') target.before(element);
      else if (position === 'after') target.after(element);
      else if (position === 'replace') target.replaceWith(element);
      else if (position === 'first') target.prepend(element);
      else if (typeof position === 'number') target.insertBefore(element, target.children[position] || null);
      else target.append(element);
      return element;
    },
    destroy(target) {
      node(target)?.remove?.();
    },
    clone(target) {
      return node(target)?.cloneNode(true);
    },
    empty(target) {
      const element = node(target);
      if (element) element.replaceChildren();
    },
    style(target, property, value) {
      const element = node(target);
      if (!element) return undefined;
      if (typeof property === 'object') {
        for (const [name, next] of Object.entries(property)) dojo.style(element, name, next);
        return undefined;
      }
      if (value === undefined) {
        const computed = property.startsWith('--')
          ? getComputedStyle(element).getPropertyValue(property)
          : getComputedStyle(element)[property];
        return /^-?(?:\d+|\d*\.\d+)(?:px)?$/.test(computed) ? Number.parseFloat(computed) : computed;
      }
      if (property.startsWith('--')) element.style.setProperty(property, value);
      else element.style[property] = value;
      return value;
    },
    setStyle(target, property, value) {
      return dojo.style(target, property, value);
    },
    attr(target, name, value) {
      const element = node(target);
      if (!element) return undefined;
      if (typeof name === 'object') {
        for (const [key, next] of Object.entries(name)) dojo.attr(element, key, next);
        return name;
      }
      if (value === undefined) return element.getAttribute(name);
      element.setAttribute(name, value);
      return value;
    },
    removeAttr(target, name) {
      node(target)?.removeAttribute(name);
    },
    addClass(target, value) {
      node(target)?.classList.add(...classes(value));
    },
    removeClass(target, value) {
      node(target)?.classList.remove(...classes(value));
    },
    toggleClass(target, value, force) {
      node(target)?.classList.toggle(classes(value)[0], force);
    },
    hasClass(target, value) {
      return !!node(target)?.classList.contains(classes(value)[0]);
    },
    position(target, includeScroll = false) {
      const element = node(target);
      if (!element) return { x: 0, y: 0, w: window.innerWidth, h: window.innerHeight };
      const rect = element.getBoundingClientRect();
      return {
        x: rect.left + (includeScroll ? window.scrollX : 0),
        y: rect.top + (includeScroll ? window.scrollY : 0),
        w: rect.width,
        h: rect.height,
      };
    },
    fadeIn(config) {
      return dojo.animateProperty({ ...config, properties: { opacity: { end: 1 } } });
    },
    fadeOut(config) {
      return dojo.animateProperty({ ...config, properties: { opacity: { end: 0 } } });
    },
    animateProperty(config = {}) {
      return animation(config, item => {
        const values = {};
        for (const [property, definition] of Object.entries(config.properties || {})) {
          const end = definition && typeof definition === 'object' && 'end' in definition ? definition.end : definition;
          values[property] = typeof end === 'number' ? `${end}px` : String(end);
          if (item.node && property in item.node.style) {
            item.node.style[property] = typeof end === 'number' && property !== 'opacity' ? `${end}px` : String(end);
          }
        }
        return values;
      });
    },
    connect(target, event, context, method) {
      const subject = node(target);
      if (!subject) return null;
      const callback = handlerFor(context, method);
      const rawEvent = String(event);
      const eventName = rawEvent.replace(/^on/, '');
      let handle;
      if (subject.addEventListener) {
        subject.addEventListener(eventName, callback);
        handle = { subject, eventName, callback };
      } else {
        subject.__dojoEvents ||= {};
        subject.__dojoEvents[rawEvent] ||= [];
        subject.__dojoEvents[rawEvent].push(callback);
        handle = { subject, eventName: rawEvent, callback, custom: true };
      }
      eventHandles.push(handle);
      return handle;
    },
    disconnect(handle) {
      if (!handle) return;
      if (handle.custom) {
        const callbacks = handle.subject.__dojoEvents?.[handle.eventName] || [];
        handle.subject.__dojoEvents[handle.eventName] = callbacks.filter(callback => callback !== handle.callback);
      } else {
        handle.subject.removeEventListener(handle.eventName, handle.callback);
      }
    },
    subscribe(name, context, method) {
      subscriptions.set(name, [...(subscriptions.get(name) || []), { context, method }]);
    },
    publish(name, payload) {
      for (const subscription of subscriptions.get(name) || []) {
        handlerFor(subscription.context, subscription.method)(payload);
      }
    },
    stopEvent(event) {
      event.preventDefault();
      event.stopPropagation();
    },
    cookie(name, value, options = {}) {
      if (value === undefined) {
        const match = document.cookie.split('; ').find(entry => entry.startsWith(`${encodeURIComponent(name)}=`));
        return match ? decodeURIComponent(match.split('=').slice(1).join('=')) : undefined;
      }
      const expires = value === null || options.expires < 0 ? '; Max-Age=0' : '';
      document.cookie = `${encodeURIComponent(name)}=${encodeURIComponent(value ?? '')}; Path=/${expires}`;
      return value;
    },
  };

  function assignPath(name, value) {
    const parts = name.split('.');
    let target = window;
    while (parts.length > 1) {
      const part = parts.shift();
      target[part] ||= {};
      target = target[part];
    }
    target[parts[0]] = value;
  }

  function declare(name, bases, properties = {}) {
    const baseList = Array.isArray(bases) ? bases.filter(Boolean) : bases ? [bases] : [];
    function Declared(...args) {
      baseList.forEach(base => base.apply(this, args));
      properties.constructor?.apply(this, args);
    }
    baseList.forEach(base => Object.assign(Declared.prototype, base.prototype));
    for (const [key, value] of Object.entries(properties)) {
      if (key !== 'constructor') Declared.prototype[key] = value;
    }
    if (name) assignPath(name, Declared);
    return Declared;
  }

  function substitute(template, values = {}) {
    return String(template).replace(/\$\{([^}]+)\}/g, (_match, key) => {
      const value = key.split('.').reduce((result, part) => result == null ? '' : result[part], values);
      return value && typeof value === 'object' && 'log' in value
        ? substitute(value.log, value.args || {})
        : value ?? '';
    });
  }

  function Counter() {
    this.current_value = 0;
    this.element = null;
  }
  Counter.prototype.create = function create(target) {
    this.element = node(target);
  };
  Counter.prototype.setValue = function setValue(value) {
    this.current_value = Number(value) || 0;
    if (this.element) this.element.textContent = String(this.current_value);
  };
  Counter.prototype.incValue = function incValue(value) {
    this.setValue(this.current_value + Number(value));
  };
  Counter.prototype.getValue = function getValue() {
    return this.current_value;
  };

  function NotifQueue() {}
  NotifQueue.prototype.setSynchronous = function setSynchronous() {};
  NotifQueue.prototype.setSynchronousDuration = function setSynchronousDuration() {};

  function GameGui() {
    this.player_id = 1;
    this.gamedatas = {};
    this.notifqueue = new NotifQueue();
    this.scoreCtrl = {};
    this.tooltips = {};
    this.isLoadingComplete = true;
    this.isSpectator = false;
    this.instantaneousMode = false;
  }
  GameGui.prototype.showMessage = function showMessage(message, type) {
    console[type === 'error' ? 'error' : 'log'](message);
  };
  GameGui.prototype.format_string = substitute;
  GameGui.prototype.format_string_recursive = substitute;
  GameGui.prototype.format_block = function formatBlock(name, values = {}) {
    const template = window[name];
    if (typeof template !== 'string') throw new Error(`Missing template ${name}`);
    return substitute(template, values);
  };
  GameGui.prototype.addTooltip = function addTooltip(id, text) {
    const element = node(id);
    if (element) element.title = text || '';
  };
  GameGui.prototype.addTooltipHtml = function addTooltipHtml(id, html) {
    const element = node(id);
    if (element) element.dataset.tooltip = html || '';
  };
  GameGui.prototype.addTooltipToClass = function addTooltipToClass(className, text) {
    query(`.${className}`).forEach(element => element.title = text || '');
  };
  GameGui.prototype.addActionButton = function addActionButton(id, label, callback, container = 'generalactions', _unused, color = 'gray') {
    const target = node(container) || node('generalactions');
    const button = document.createElement('button');
    button.id = id;
    button.type = 'button';
    button.className = `bgabutton bgabutton_${color}`;
    button.innerHTML = label;
    button.addEventListener('click', handlerFor(this, callback));
    target?.append(button);
    return button;
  };
  GameGui.prototype.removeActionButtons = function removeActionButtons() {
    node('generalactions')?.replaceChildren();
  };
  GameGui.prototype.ajaxcall = function ajaxcall(_url, _data, context, _success, failure) {
    failure?.call(context, true, 'Unsupported local action', 'local');
  };
  GameGui.prototype.checkPossibleActions = function checkPossibleActions(action) {
    const actions = this.gamedatas?.gamestate?.possibleactions;
    return !Array.isArray(actions) || actions.includes(action);
  };
  GameGui.prototype.checkAction = function checkAction(action) {
    return this.isCurrentPlayerActive() && this.checkPossibleActions(action);
  };
  GameGui.prototype.isCurrentPlayerActive = function isCurrentPlayerActive() {
    return String(this.player_id) === String(window.localBga.activePlayerId);
  };
  GameGui.prototype.getActivePlayerId = function getActivePlayerId() {
    return Number(window.localBga.activePlayerId);
  };
  GameGui.prototype.setLoader = function setLoader(value) {
    if (value >= 100) this.isLoadingComplete = true;
  };
  GameGui.prototype.dontPreloadImage = function dontPreloadImage() {};
  GameGui.prototype.placeOnObjectPos = function placeOnObjectPos(source, target, x = 0, y = 0) {
    const element = node(source);
    const destination = node(target);
    if (!element || !destination) return element;
    const rect = destination.getBoundingClientRect();
    element.style.position = 'absolute';
    const parent = element.offsetParent || document.body;
    const parentRect = parent.getBoundingClientRect();
    element.style.left = `${rect.left - parentRect.left + parent.scrollLeft - parent.clientLeft + Number(x)}px`;
    element.style.top = `${rect.top - parentRect.top + parent.scrollTop - parent.clientTop + Number(y)}px`;
    return element;
  };
  GameGui.prototype.placeOnObject = function placeOnObject(source, target) {
    return this.placeOnObjectPos(source, target);
  };
  GameGui.prototype.slideToObjectPos = function slideToObjectPos(source, target, x = 0, y = 0) {
    return animation({ node: source }, () => {
      this.placeOnObjectPos(source, target, x, y);
      return {};
    });
  };
  GameGui.prototype.slideToObject = function slideToObject(source, target) {
    return this.slideToObjectPos(source, target);
  };
  GameGui.prototype.slideToObjectAndDestroy = function slideToObjectAndDestroy(source) {
    return animation({ node: source }, item => {
      item.node?.remove();
      return {};
    });
  };
  GameGui.prototype.fadeOutAndDestroy = function fadeOutAndDestroy(source) {
    const fade = dojo.fadeOut({ node: source, onEnd: () => dojo.destroy(source) });
    fade.play();
    return fade;
  };
  GameGui.prototype.attachToNewParent = function attachToNewParent(source, target) {
    const element = node(source);
    node(target)?.append(element);
    return element;
  };
  GameGui.prototype.setClientState = function setClientState(name, details = {}) {
    this.onEnteringState?.(name, { args: details.args || details });
    this.onUpdateActionButtons?.(name, details.args || details);
  };
  GameGui.prototype.restoreServerGameState = function restoreServerGameState() {
    const state = this.gamedatas?.gamestate;
    if (state) this.onEnteringState?.(state.name, { args: state.args || {} });
  };
  // Like BGA: the active player reads descriptionmyturn, everyone else reads
  // description, and the state's args fill placeholders such as ${ageRoman}.
  GameGui.prototype.updatePageTitle = function updatePageTitle() {
    const state = this.gamedatas?.gamestate;
    const title = node('pagemaintitletext');
    if (!state || !title) return;
    const activeId = window.localBga?.activePlayerId;
    const mine = this.isCurrentPlayerActive();
    const template = (mine ? state.descriptionmyturn : state.description)
      || state.description || state.descriptionmyturn || state.name;
    const activeName = node(`player_name_${activeId}`)?.textContent
      || this.gamedatas.players?.[activeId]?.name || 'Active player';
    title.textContent = substitute(template, { ...(state.args || {}), you: 'You', actplayer: activeName });
  };

  // dijit.Tooltip with delegated selectors. All tooltips share one popup. When
  // several match the pointer, the one registered last wins, so a card's full
  // tooltip is shown instead of the short label of the coin on it.
  let tooltips = [];
  let hovered = null;
  let tooltipTimer = null;
  let hoverFrame = null;
  let tooltipListeners = false;

  function tooltipAt(target) {
    for (let index = tooltips.length - 1; index >= 0; index -= 1) {
      const root = node(tooltips[index].connectId);
      const anchor = target?.closest?.(tooltips[index].selector);
      if (anchor && root === tooltips[index].root && root.contains(anchor)) {
        return { tooltip: tooltips[index], anchor };
      }
    }
    return null;
  }

  function hideTooltip() {
    clearTimeout(tooltipTimer);
    const popup = node('dijit__MasterTooltip_0');
    if (popup) popup.hidden = true;
  }

  function placeTooltip(popup, anchor, positions = ['above', 'below', 'after', 'before']) {
    const gap = 8;
    const box = anchor.getBoundingClientRect();
    const { width, height } = popup.getBoundingClientRect();
    const [viewWidth, viewHeight] = [document.documentElement.clientWidth, window.innerHeight];
    const centerX = box.left + (box.width - width) / 2;
    const centerY = box.top + (box.height - height) / 2;
    const places = {
      above: [centerX, box.top - height - gap, box.top - height - gap >= 0],
      below: [centerX, box.bottom + gap, box.bottom + gap + height <= viewHeight],
      before: [box.left - width - gap, centerY, box.left - width - gap >= 0],
      after: [box.right + gap, centerY, box.right + gap + width <= viewWidth],
    };
    const wanted = [...positions, 'above', 'below', 'after', 'before'].map(name => places[name.split('-')[0]]);
    const [left, top] = wanted.find(place => place[2]) ?? wanted[0];
    popup.style.left = `${Math.max(0, Math.min(left, viewWidth - width))}px`;
    popup.style.top = `${Math.max(0, Math.min(top, viewHeight - height))}px`;
  }

  function showTooltip({ tooltip, anchor }) {
    if (!anchor.isConnected) return;
    let content;
    try {
      content = tooltip.getContent ? tooltip.getContent(anchor) : tooltip.label;
    } catch (error) {
      console.warn('Tooltip failed:', error);
    }
    if (!content) return;
    let popup = node('dijit__MasterTooltip_0');
    if (!popup) {
      popup = document.createElement('div');
      popup.id = 'dijit__MasterTooltip_0';
      popup.className = 'dijitTooltip';
      popup.setAttribute('role', 'tooltip');
      document.body.append(popup);
    }
    popup.innerHTML = `<div class="dijitTooltipContents">${content}</div>`;
    popup.hidden = false;
    placeTooltip(popup, anchor, tooltip.position);
  }

  function hoverTooltip(target) {
    const next = tooltipAt(target);
    if (next?.anchor === hovered?.anchor && next?.tooltip === hovered?.tooltip) return;
    hideTooltip();
    hovered = next;
    if (next) tooltipTimer = setTimeout(showTooltip, next.tooltip.showDelay ?? 400, next);
  }

  // The table is inert while the AI thinks and in replays, so it gets no
  // pointer events. Costs are still worth reading then: look up the element
  // under the pointer as if the table were not inert.
  function onPointerMove(event) {
    const area = node('game_play_area');
    if (!area?.inert) {
      hoverTooltip(event.target);
      return;
    }
    cancelAnimationFrame(hoverFrame);
    hoverFrame = requestAnimationFrame(() => {
      if (!area.inert) return;
      area.inert = false;
      const target = document.elementFromPoint(event.clientX, event.clientY);
      area.inert = true;
      hoverTooltip(target);
    });
  }

  function Tooltip(options = {}) {
    Object.assign(this, options);
    this.root = node(this.connectId);
    if (!tooltipListeners) {
      tooltipListeners = true;
      document.addEventListener('mousemove', onPointerMove, true);
      document.addEventListener('scroll', () => hoverTooltip(null), true);
      document.documentElement.addEventListener('mouseleave', () => hoverTooltip(null));
    }
    tooltips.push(this);
  }
  Tooltip.prototype.close = function close() {
    if (hovered?.tooltip === this) hideTooltip();
  };

  function moduleUrl(dependency) {
    if (moduleRegistry.has(dependency)) return dependency;
    return dependency.startsWith('/') ? dependency : `/${dependency}`;
  }

  async function evaluateModule(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Unable to load ${url}: ${response.status}`);
    currentModuleUrl = url;
    try {
      (0, eval)(`${await response.text()}\n//# sourceURL=${url}`);
    } finally {
      currentModuleUrl = null;
    }
    if (!moduleRegistry.has(url)) moduleRegistry.set(url, {});
  }

  async function loadAmdModule(dependency) {
    const url = moduleUrl(dependency);
    if (!moduleRegistry.has(url)) await evaluateModule(url);
    const record = moduleRegistry.get(url);
    if (!record?.factory || record.initialized) return record?.value ?? record;
    const values = [];
    for (const next of record.dependencies) values.push(await loadAmdModule(next));
    record.value = record.factory(...values);
    record.initialized = true;
    return record.value;
  }

  window.define = (dependencies, factory) => {
    moduleRegistry.set(currentModuleUrl, { dependencies, factory, initialized: false, value: null });
  };
  window.define.amd = {};
  window.$ = node;
  window._ = value => value;
  window.g_archive_mode = false;
  window.g_gamethemeurl = '/';
  window.isDebug = true;
  window.dojo = dojo;
  window.ebg = { core: { gamegui: GameGui }, counter: Counter };
  window.bgagame = {};
  window.dijit = { Tooltip };

  moduleRegistry.set('dojo', dojo);
  moduleRegistry.set('dojo/_base/declare', declare);
  moduleRegistry.set('dojo/query', query);
  moduleRegistry.set('dojo/NodeList-traverse', {});
  moduleRegistry.set('dojo/on', (target, event, callback) => dojo.connect(target, event, callback));
  moduleRegistry.set('dojo/dom', { byId: node });
  moduleRegistry.set('dojo/cookie', dojo.cookie);
  moduleRegistry.set('ebg/core/gamegui', GameGui);
  moduleRegistry.set('ebg/counter', Counter);

  window.localBga = {
    activePlayerId: null,
    loadAmdModule,
    beginEventScope() {
      hoverTooltip(null);
      const scope = {
        eventHandles: eventHandles.splice(0),
        subscriptions: new Map(
          [...subscriptions].map(([name, entries]) => [name, [...entries]]),
        ),
      };
      subscriptions.clear();
      return scope;
    },
    commitEventScope(scope) {
      scope.eventHandles.forEach(dojo.disconnect);
      tooltips = tooltips.filter(tooltip => tooltip.root?.isConnected);
    },
    rollbackEventScope(scope) {
      eventHandles.splice(0).forEach(dojo.disconnect);
      eventHandles.push(...scope.eventHandles);
      subscriptions.clear();
      for (const [name, entries] of scope.subscriptions) {
        subscriptions.set(name, entries);
      }
    },
    resetEvents() {
      eventHandles.splice(0).forEach(dojo.disconnect);
      subscriptions.clear();
    },
  };
})();
