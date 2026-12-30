// How the screen talks to the API.
import axios from 'axios';

// Deployed, the API is on the same address as the screen; in development it is
// the local server.  VITE_API_URL overrides both.
const BASE = (import.meta.env.VITE_API_URL ?? (import.meta.env.DEV ? 'http://localhost:8000' : '')).replace(/\/$/, '');

// Identifies this browser tab, so that on the public demo each visitor sees
// only their own practice cases.
function sessionId() {
  let id = sessionStorage.getItem('airward-session');
  if (!id) {
    id = Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, '0')).join('');
    sessionStorage.setItem('airward-session', id);
  }
  return id;
}

export const api = axios.create({ baseURL: BASE, timeout: 90000 });

api.interceptors.request.use((config) => {
  config.headers['X-Demo-Session'] = sessionId();
  const token = sessionStorage.getItem('airward-token');
  if (token) config.headers['X-Write-Token'] = token;
  return config;
});

// A server that was asleep answers late or with a gateway error at first.
export const isStartingUp = (error) => !error.response || [502, 503, 504].includes(error.response.status);

export const detail = (error, fallback) => {
  const text = error.response?.data?.detail;
  return typeof text === 'string' ? text : fallback;
};
