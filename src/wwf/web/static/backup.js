// Browser storage only: ask the browser to keep the games, and export or import them as a file.
(function () {
  "use strict";
  if (navigator.storage && navigator.storage.persist) navigator.storage.persist().catch(() => {});

  const section = document.getElementById("backup");
  if (!section) return;
  section.hidden = false;
  const status = document.getElementById("backup-status");

  document.getElementById("backup-export").addEventListener("click", async () => {
    const pictures = (await wwfStore.pictures()).map((p) => ({
      key: p.key, type: p.type, data: wwfStore.toBase64(p.data),
    }));
    const games = await wwfStore.games();
    const file = new Blob([JSON.stringify({ format: "wwf-games", version: 1, games, pictures })],
      { type: "application/json" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(file);
    link.download = "wwf-games-" + new Date().toISOString().slice(0, 10) + ".json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    status.textContent = "Exported " + games.length + " game" + (games.length === 1 ? "." : "s.");
  });

  document.getElementById("backup-import").addEventListener("change", async (e) => {
    const input = e.target;
    if (!input.files.length) return;
    try {
      const data = JSON.parse(await input.files[0].text());
      if (data.format !== "wwf-games" || !Array.isArray(data.games)) throw new Error("format");
      const have = new Set((await wwfStore.games()).map((g) => g.id));
      const clashes = data.games.filter((g) => have.has(g.id)).length;
      if (clashes && !confirm("Replace " + clashes + " game(s) already here with the ones in the file?")) return;
      await wwfStore.apply({
        games: Object.fromEntries(data.games.map((g) => [g.id, g])),
        pictures: (data.pictures || []).map((p) => ({
          key: p.key, type: p.type, data: wwfStore.fromBase64(p.data),
        })),
      });
      location.reload();
    } catch (err) {
      status.textContent = "That file isn't an export of WWF Solver games.";
    } finally {
      input.value = "";
    }
  });
})();
