// Relay: browser (https) -> this function (hkg1) -> robot keyed streamer via frp (http). Secrets are Vercel env vars.
const crypto = require('crypto');
const PORTS = { A: Number(process.env.PORT_A), B: Number(process.env.PORT_B) };
const OK = new Set(['head.jpg', 'wrist.jpg', 'depth.jpg', 'state.json']);
const eq = (a, b) => { a = Buffer.from(a || ''); b = Buffer.from(b || ''); return a.length === b.length && crypto.timingSafeEqual(a, b); };
module.exports = async (req, res) => {
  res.setHeader('cache-control', 'no-store');
  if (!process.env.PAGE_KEY || !eq(req.headers['x-page-key'], process.env.PAGE_KEY)) return res.status(403).json({ error: '口令错误' });
  const { bot, p } = req.query;
  if (!PORTS[bot] || !OK.has(p)) return res.status(400).json({ error: 'bad request' });
  try {
    const r = await fetch(`http://${process.env.FRP_HOST}:${PORTS[bot]}/${p}`, { headers: { 'X-Stream-Key': process.env.STREAM_KEY }, signal: AbortSignal.timeout(8000) });
    const body = Buffer.from(await r.arrayBuffer());
    res.status(r.status).setHeader('content-type', r.headers.get('content-type') || 'application/octet-stream');
    res.send(body);
  } catch (e) { res.status(502).json({ error: '机器人无响应：' + e.message }); }
};
