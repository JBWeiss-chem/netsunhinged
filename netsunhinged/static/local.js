// Static build only: the API of server.py, answered by Python in a Web Worker (worker.js) instead
// of a server. While an analysis runs the worker is busy; its progress is pushed here, so polling
// /api/job is answered at once. Other requests wait until the analysis has finished.
export function start() {
  const status = document.getElementById('pyStatus');
  const { pyodide, package: pkg } = document.documentElement.dataset;
  const worker = new Worker(`worker.js?${new URLSearchParams({ pyodide, package: pkg })}`, { type: 'module' });
  const pending = new Map(), jobs = new Map();
  let seq = 0, fatal = null;

  worker.onmessage = ({ data }) => {
    if (data.job) {
      try { jobs.set(data.job, JSON.parse(data.text)); } catch (e) {
        jobs.set(data.job, { status: 'error', progress: 0, message: `Invalid result: ${e.message}` });
      }
      return;
    }
    if ('loading' in data) {
      status.hidden = !data.loading;
      status.textContent = data.loading || '';
      return;
    }
    if (data.fatal) {
      fatal = new Error(`The Python runtime could not be started: ${data.fatal}`);
      status.hidden = false;
      status.textContent = fatal.message;
      pending.forEach((p) => p.reject(fatal));
      pending.clear();
      return;
    }
    const p = pending.get(data.id);
    pending.delete(data.id);
    let j;
    try { j = JSON.parse(data.text); } catch (e) { p.reject(new Error(`Invalid reply: ${e.message}`)); return; }
    if (j.error) { p.reject(Object.assign(new Error(j.error), { status: data.status })); return; }
    if (p.path === '/api/analyze') jobs.set(j.job, { status: 'running', progress: 0, message: 'starting' });
    p.resolve(j);
  };

  return (url, body) => {
    const [path, query = ''] = url.split('?');
    if (path === '/api/job') {
      const job = jobs.get(new URLSearchParams(query).get('job'));
      if (job) return Promise.resolve(job);
    }
    if (fatal) return Promise.reject(fatal);
    return new Promise((resolve, reject) => {
      const id = ++seq;
      pending.set(id, { resolve, reject, path });
      worker.postMessage({ id, method: body ? 'POST' : 'GET', path, query, body: body ? JSON.stringify(body) : '' });
    });
  };
}
