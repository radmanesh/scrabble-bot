// The browser's copy of the games and pictures (IndexedDB), used by the service worker (sw.js)
// and by the page for export and import (backup.js).
(function (scope) {
  "use strict";
  const DB_NAME = "wwf";

  function open() {
    return new Promise((ok, fail) => {
      const request = indexedDB.open(DB_NAME, 1);
      request.onupgradeneeded = () => {
        request.result.createObjectStore("games");     // game id -> game
        request.result.createObjectStore("pictures");  // "gameid/pictureid" -> {type, data}
      };
      request.onsuccess = () => ok(request.result);
      request.onerror = () => fail(request.error);
    });
  }

  // Run `work` in one transaction; resolves with its result once everything is written.
  async function transaction(mode, work) {
    const db = await open();
    try {
      return await new Promise((ok, fail) => {
        const tx = db.transaction(["games", "pictures"], mode);
        const result = work(tx.objectStore("games"), tx.objectStore("pictures"));
        tx.oncomplete = () => ok(result && "result" in result ? result.result : undefined);
        tx.onerror = tx.onabort = () => fail(tx.error);
      });
    } finally {
      db.close();
    }
  }

  const gameKeys = (id) => IDBKeyRange.bound(id + "/", id + "/\uffff");

  scope.wwfStore = {
    game: (id) => transaction("readonly", (games) => games.get(id)),
    games: () => transaction("readonly", (games) => games.getAll()),
    picture: (gameId, pictureId) =>
      transaction("readonly", (games, pictures) => pictures.get(gameId + "/" + pictureId)),
    async pictures() {
      let keys, values;
      await transaction("readonly", (games, pictures) => {
        keys = pictures.getAllKeys();
        values = pictures.getAll();
      });
      return keys.result.map((key, i) => ({ key, ...values.result[i] }));
    },
    // games: {id: game}; pictures: [{key, type, data}]; deleted: [game id]
    // Pictures are kept as bytes (ArrayBuffer): Safari can refuse to store a Blob.
    apply({ games = {}, pictures = [], deleted = [] }) {
      return transaction("readwrite", (gameStore, pictureStore) => {
        pictures.forEach((p) => pictureStore.put({ type: p.type, data: p.data }, p.key));
        Object.entries(games).forEach(([id, game]) => gameStore.put(game, id));
        deleted.forEach((id) => { gameStore.delete(id); pictureStore.delete(gameKeys(id)); });
      });
    },
    fromBase64: (data) => Uint8Array.from(atob(data), (ch) => ch.charCodeAt(0)).buffer,
    toBase64(buffer) {
      const bytes = new Uint8Array(buffer);
      let text = "";
      for (let i = 0; i < bytes.length; i += 0x8000) {
        text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
      }
      return btoa(text);
    },
  };
})(self);
