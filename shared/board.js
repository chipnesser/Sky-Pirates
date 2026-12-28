// High scores, one board per game, kept on this device. (Set ONLINE later to share them.)
(function () {
  const G = window.GAME + '-', KEEP = 10, store = (k, v) => { try { if (v === undefined) return JSON.parse(localStorage.getItem(G + k)); localStorage.setItem(G + k, JSON.stringify(v)); } catch (e) { return null; } };
  let key = 'board', mine = []; const load = () => mine = (store(key) || []).filter(e => e && e.s > 0).slice(0, KEEP); load();
  window.Board = { store, use(track) { key = 'board' + track; load(); }, get mine() { return mine; }, who: () => store('who') || 'AAA', fits: s => s > 0 && (mine.length < KEEP || s > mine[mine.length - 1].s), next(s) { let t = null; for (const e of mine) if (e.s > s && (!t || e.s < t.s)) t = e; return t; }, sign(n, s) { const e = { n, s }; store('who', n); mine = mine.concat(e).sort((a, b) => b.s - a.s).slice(0, KEEP); store(key, mine); return e; } };
})();
