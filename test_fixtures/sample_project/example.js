/**
 * Sample project file for testing the RAG ingestion pipeline.
 * Implements a simple LRU Cache using a Map + doubly-linked list pattern.
 */

class ListNode {
  constructor(key, val) {
    this.key = key;
    this.val = val;
    this.prev = null;
    this.next = null;
  }
}

class LRUCache {
  constructor(capacity) {
    this.capacity = capacity;
    this.cache = new Map(); // key → ListNode
    // Sentinel head and tail nodes
    this.head = new ListNode(0, 0);
    this.tail = new ListNode(0, 0);
    this.head.next = this.tail;
    this.tail.prev = this.head;
  }

  /**
   * Get a value from the cache.
   * Move accessed node to the front (most recently used).
   * @param {number} key
   * @returns {number} value or -1 if not found
   */
  get(key) {
    if (!this.cache.has(key)) return -1;
    const node = this.cache.get(key);
    this._remove(node);
    this._insertFront(node);
    return node.val;
  }

  /**
   * Insert or update a key-value pair.
   * Evict the LRU item if over capacity.
   * @param {number} key
   * @param {number} value
   */
  put(key, value) {
    if (this.cache.has(key)) {
      this._remove(this.cache.get(key));
    }
    const node = new ListNode(key, value);
    this._insertFront(node);
    this.cache.set(key, node);

    if (this.cache.size > this.capacity) {
      // Evict LRU: the node just before tail
      const lru = this.tail.prev;
      this._remove(lru);
      this.cache.delete(lru.key);
    }
  }

  /** Remove a node from the doubly-linked list. */
  _remove(node) {
    node.prev.next = node.next;
    node.next.prev = node.prev;
  }

  /** Insert a node right after head (most recently used position). */
  _insertFront(node) {
    node.next = this.head.next;
    node.prev = this.head;
    this.head.next.prev = node;
    this.head.next = node;
  }
}

// --- Async API fetcher with retry ---

async function fetchWithRetry(url, options = {}, retries = 3, delay = 500) {
  for (let attempt = 1; attempt <= retries; attempt++) {
    try {
      const response = await fetch(url, options);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return await response.json();
    } catch (err) {
      if (attempt === retries) throw err;
      await new Promise((res) => setTimeout(res, delay * attempt));
    }
  }
}

// --- Simple event emitter ---

class EventEmitter {
  constructor() {
    this._events = {};
  }

  on(event, listener) {
    if (!this._events[event]) this._events[event] = [];
    this._events[event].push(listener);
    return this;
  }

  emit(event, ...args) {
    (this._events[event] || []).forEach((fn) => fn(...args));
  }

  off(event, listener) {
    if (!this._events[event]) return;
    this._events[event] = this._events[event].filter((fn) => fn !== listener);
  }
}

module.exports = { LRUCache, fetchWithRetry, EventEmitter };