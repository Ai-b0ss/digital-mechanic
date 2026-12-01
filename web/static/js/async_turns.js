export function createAsyncTurns({ req, cp, enc, genId, ApiError }) {
  const wait = (ms, signal) => new Promise((resolve, reject) => {
    if (signal?.aborted) { reject(new DOMException("Aborted", "AbortError")); return; }
    let timer;
    const done = () => { signal?.removeEventListener("abort", abort); resolve(); };
    const abort = () => { clearTimeout(timer); signal?.removeEventListener("abort", abort); reject(new DOMException("Aborted", "AbortError")); };
    timer = setTimeout(done, ms);
    signal?.addEventListener("abort", abort, { once: true });
  });
  const retryableTransport = (err) => (
    err?.name !== "AbortError"
    && (err?.status === 0 || [429, 502, 503, 504].includes(err?.status))
    && (!err?.code || /^(HTTP_|NETWORK_ERROR|RATE_LIMITED)/.test(err.code))
  );
  async function pollJob(path, signal) {
    const deadline = Date.now() + 360000;
    let failures = 0;
    let polls = 0;
    while (Date.now() < deadline) {
      const delay = failures ? Math.min(5000, 2000 + failures * 500) : (polls++ ? 2500 : 300);
      await wait(delay, signal);
      try {
        const r = await req("GET", path, { auth: true, signal });
        failures = 0;
        if (r.status !== 202) return r.data;
      } catch (err) {
        if (!retryableTransport(err) || ++failures > 8) throw err;
      }
    }
    throw new ApiError({
      status: 504,
      code: "TURN_TIMEOUT",
      messageRu: "Операция выполняется дольше ожидаемого. Обновите состояние сессии.",
      retryable: false,
    });
  }
  async function startJob(chatId, kind, content, opts = {}) {
    const body = { kind, request_id: genId(), ...(kind === "message" ? { content } : {}) };
    let res;
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        res = await req("POST", cp(chatId, "/turn-jobs"), {
          auth: true,
          body,
          signal: opts.signal,
          contextVersion: opts.contextVersion,
        });
        break;
      } catch (err) {
        if (attempt === 2 || !retryableTransport(err)) throw err;
        await wait(1500, opts.signal);
      }
    }
    if (res.status !== 202) return res.data;
    return pollJob(cp(chatId, "/turn-jobs/" + enc(body.request_id)), opts.signal);
  }
  return {
    startJob,
    resumeTurn: (chatId, jobId, opts = {}) => pollJob(cp(chatId, "/turn-jobs/" + enc(jobId)), opts.signal),
  };
}
