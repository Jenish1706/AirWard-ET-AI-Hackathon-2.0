import React, { useEffect, useState } from 'react';
import { api } from './api';

const W = 640;
const H = 240;
const LEFT = 36;
const RIGHT = 8;
const TOP = 8;
const BOTTOM = 24;
const PAST = 48;
const AHEAD = 72;

const x = (hour) => LEFT + ((hour + PAST) / (PAST + AHEAD)) * (W - LEFT - RIGHT);

// SVG path through the values that exist; a gap in the readings breaks the line.
function path(values, first, y) {
  let d = '';
  let pen = false;
  values.forEach((v, i) => {
    if (v == null) { pen = false; return; }
    d += `${pen ? 'L' : 'M'}${x(first + i).toFixed(1)},${y(v).toFixed(1)}`;
    pen = true;
  });
  return d;
}

export default function ForecastChart({ city, time, stations, station, onStation }) {
  const [loaded, setLoaded] = useState(null);
  const id = stations.some((s) => s.station_id === station) ? station : stations[0]?.station_id;
  const key = `${city}|${time}|${id}`;

  useEffect(() => {
    if (id == null) return undefined;
    const controller = new AbortController();
    api.get('/api/officer/forecast', { params: { city, timestamp: time, station: id }, signal: controller.signal })
      .then((r) => setLoaded({ key, data: r.data }))
      .catch(() => { if (!controller.signal.aborted) setLoaded({ key, data: null }); });
    return () => controller.abort();
  }, [city, time, id, key]);

  const data = loaded?.key === key ? loaded.data : null;
  const known = data ? [...data.past, ...data.high, ...data.measured_later].filter((v) => v != null) : [];
  const max = Math.max(100, ...known) * 1.05;
  const y = (v) => TOP + (1 - v / max) * (H - TOP - BOTTOM);
  // Category limits as gridlines, leaving out any that would print on top of the one below.
  const lines = [30, 60, 90, 120, 250, 380].filter((v) => v < max).reduce(
    (kept, v) => (y(kept.at(-1) ?? 0) - y(v) >= 12 ? [...kept, v] : kept), []);

  return (
    <section className="card">
      <h2>Forecast at one monitor <span>48 hours back, 72 hours ahead, PM2.5 µg/m³</span></h2>
      <select value={id ?? ''} onChange={(e) => onStation(Number(e.target.value))} aria-label="Monitor">
        {stations.map((s) => <option key={s.station_id} value={s.station_id}>{s.name}</option>)}
      </select>
      {id == null && <p className="quiet">No monitor reported in this hour, so there is no forecast to show.</p>}
      {id != null && !data && <p className="quiet" role="status">{loaded?.key === key ? 'The forecast could not be loaded.' : 'Loading the forecast…'}</p>}
      {data && data.forecast[0] == null && <p className="quiet">No monitor in this city reported around this time, so there is no forecast.</p>}
      {data && data.forecast[0] != null && (
        <>
          <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img"
            aria-label={`${data.station}: now ${data.forecast[0]}, in 24 hours ${data.forecast[24]}, in 72 hours ${data.forecast[72]} micrograms per cubic metre`}>
            {lines.map((v) => (
              <g key={v}>
                <line x1={LEFT} x2={W - RIGHT} y1={y(v)} y2={y(v)} className="gridline" />
                <text x={LEFT - 4} y={y(v) + 3} textAnchor="end">{v}</text>
              </g>
            ))}
            {[-48, -24, 0, 24, 48, 72].map((h) => (
              <text key={h} x={x(h)} y={H - 6} textAnchor={h === 72 ? 'end' : 'middle'}>{h === 0 ? 'now' : `${h > 0 ? '+' : ''}${h} h`}</text>
            ))}
            <path className="band" d={`${path(data.high, 0, y)}${data.low.map((v, i) => [i, v]).reverse().map(([i, v]) => `L${x(i).toFixed(1)},${y(v).toFixed(1)}`).join('')}Z`} />
            <line x1={x(0)} x2={x(0)} y1={TOP} y2={H - BOTTOM} className="now" />
            <path className="measured" d={path(data.past, -PAST, y)} />
            <path className="later" d={path(data.measured_later, 0, y)} />
            <path className="predicted" d={path(data.forecast, 0, y)} />
          </svg>
          <p className="quiet legend">
            <i className="key measured" /> measured <i className="key predicted" /> forecast made at the replay time
            <i className="key band" /> 90% band <i className="key later" /> measured afterwards (the forecast never saw it)
          </p>
          <p className="note">The band comes from past errors. It is too narrow when pollution is very high.</p>
        </>
      )}
    </section>
  );
}
