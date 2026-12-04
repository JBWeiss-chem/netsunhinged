// Static build only (a module worker): runs the JSON API of server.py in Pyodide (Python compiled
// to WebAssembly), so the app needs no server. Messages from local.js: {id, method, path, query, body};
// replies: {id, status, text}. Progress of an analysis is pushed as {job, text}.
const params = new URL(self.location).searchParams;
const PYODIDE = params.get('pyodide'), PACKAGE = params.get('package');

async function init() {
  postMessage({ loading: 'Loading the Python runtime…' });
  const { loadPyodide } = await import(`${PYODIDE}pyodide.mjs`);
  const py = await loadPyodide({ indexURL: PYODIDE });
  postMessage({ loading: 'Loading numpy and scipy…' });
  await py.loadPackage(['numpy', 'scipy']);
  postMessage({ loading: 'Loading NetsUnhinged…' });
  const zip = await fetch(PACKAGE);
  if (!zip.ok) throw new Error(`${PACKAGE}: HTTP ${zip.status}`);
  py.unpackArchive(await zip.arrayBuffer(), 'zip', { extractDir: '/home/pyodide' });
  py.globals.set('post_job', (job, text) => postMessage({ job, text }));
  py.runPython(`
import os, sys
sys.path.insert(0, '/home/pyodide')
os.environ.setdefault('NU_JOB_TIMEOUT', '3600')     # WebAssembly is slower than native numpy
from netsunhinged import server
server.DEFERRED = []                                # no threads: analyses run after the reply
server.JOB_LISTENER = post_job
server.RATE_LIMITS.clear()                          # one visitor, own computer
`);
  const call = py.globals.get('server').call;
  const runDeferred = py.globals.get('server').run_deferred;
  postMessage({ loading: null });
  return { call, runDeferred };
}

const ready = init();
ready.catch((e) => postMessage({ fatal: String(e && e.message || e) }));

self.onmessage = async ({ data }) => {
  let api;
  try { api = await ready; } catch (e) { return; }
  const res = api.call(data.method, data.path, data.query, data.body);
  const [status, text] = res.toJs();
  res.destroy();
  postMessage({ id: data.id, status, text });
  api.runDeferred();
};
