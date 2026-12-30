import React, { useEffect, useState } from 'react';
import { MapContainer, TileLayer, CircleMarker, Marker, Pane, Rectangle, Tooltip, useMap } from 'react-leaflet';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import './officer.css';
import { api, detail, isStartingUp } from './api';
import ForecastChart from './ForecastChart';

const TILES = 'https://tile.openstreetmap.org/{z}/{x}/{y}.png';
const REPOSITORY = 'https://github.com/Jenish1706/AirWard-ET-AI-Hackathon-2.0';
const OUTCOMES = ['violation found', 'no violation', 'could not inspect'];

// CPCB PM2.5 categories: upper limit in µg/m³, name, map colour
const BANDS = [
  [30, 'Good', '#10b981'], [60, 'Satisfactory', '#84cc16'], [90, 'Moderate', '#f59e0b'],
  [120, 'Poor', '#f97316'], [250, 'Very poor', '#dc2626'], [Infinity, 'Severe', '#9f1239'],
];
const colour = (v) => BANDS.find(([limit]) => v <= limit)[2];

const pct = (v) => (v == null ? '—' : `${Math.round(v * 100)}%`);
// Stamps are Indian time with no zone attached, and must read the same in any
// browser.  A bare date would otherwise be taken as UTC and show a day early.
const parse = (stamp) => new Date(stamp.length === 10 ? `${stamp}T00:00` : stamp.replace(' ', 'T'));
const when = (stamp) => parse(stamp).toLocaleString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' });
const day = (stamp) => parse(stamp).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });

// The result of the latest request for `key`; older answers are dropped.
// With no url nothing is asked, and the request goes out once there is one.
// Answers with the same `group` stay up while the next one loads.
function useLatest(name, url, params, group) {
  const key = url ? name : null;
  const [state, setState] = useState({ key: null, data: null });
  useEffect(() => {
    if (!url) return undefined;
    const controller = new AbortController();
    api.get(url, { params, signal: controller.signal })
      .then((r) => setState({ key, group, data: r.data }))
      .catch(() => { if (!controller.signal.aborted) setState({ key, data: null }); });
    return () => controller.abort();
    // `key` stands for `url` and `params`
    // oxlint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  const current = state.key === key || (group != null && state.group === group);
  return key != null && current ? state.data : null;
}

// The main screen's data, waiting out a server that is still starting.
function useScreen(city, time, version) {
  const [state, setState] = useState({ key: null, data: null, error: null, waiting: false });
  const key = `${city}|${time}|${version}`;
  useEffect(() => {
    const controller = new AbortController();
    let timer;
    const request = (tries) => {
      api.get('/api/officer', { params: { city, timestamp: time }, signal: controller.signal })
        .then((r) => setState({ key, data: r.data, error: null, waiting: false }))
        .catch((error) => {
          if (controller.signal.aborted) return;
          if (isStartingUp(error) && tries < 15) {
            setState((s) => ({ ...s, error: null, waiting: true }));
            timer = setTimeout(() => request(tries + 1), 5000);
          } else {
            // what was last loaded stays up, under its own time
            setState((s) => ({ key, data: s.data, waiting: false, error: detail(error, 'The server could not be reached. Reload the page to try again.') }));
          }
        });
    };
    request(0);
    return () => { controller.abort(); clearTimeout(timer); };
  }, [city, time, key]);
  // another city's numbers are never shown under this city's name
  const data = state.data?.city === city ? state.data : null;
  return { data, error: state.key === key ? state.error : null, waiting: state.waiting, updating: data != null && state.key !== key };
}

function Recentre({ centre }) {
  const map = useMap();
  const [lat, lon] = centre;
  useEffect(() => { map.setView([lat, lon], 11); }, [map, lat, lon]);
  return null;
}

// one icon per number and state: a new object on every render would redraw each pin
const ICONS = new Map();
function numberIcon(n, selected) {
  const key = `${n}|${selected}`;
  if (!ICONS.has(key)) {
    ICONS.set(key, L.divIcon({
      className: '',
      html: `<div class="site-pin${selected ? ' selected' : ''}">${n}</div>`,
      iconSize: [22, 22],
      iconAnchor: [11, 11],
    }));
  }
  return ICONS.get(key);
}

function CityMap({ centre, data, grid, selected, onSelect, onStation }) {
  const warned = new Set(data.warnings.map((w) => w.station_id));
  return (
    <MapContainer center={centre} zoom={11} className="officer-map" preferCanvas>
      <Recentre centre={centre} />
      <TileLayer url={TILES} attribution="&copy; OpenStreetMap contributors" />
      {/* below the monitor dots, whenever it is switched on */}
      <Pane name="grid" style={{ zIndex: 350 }}>
        {grid.map((c) => (
          <Rectangle key={`${c.lat},${c.lon}`} bounds={[[c.lat - 1 / 240, c.lon - 1 / 240], [c.lat + 1 / 240, c.lon + 1 / 240]]}
            pathOptions={{ stroke: false, fillColor: colour(c.pm25), fillOpacity: 0.4 }} interactive={false} />
        ))}
      </Pane>
      {data.stations.map((s) => (
        <CircleMarker key={s.station_id} center={[s.lat, s.lon]} radius={warned.has(s.station_id) ? 9 : 6}
          eventHandlers={{ click: () => onStation(s.station_id) }}
          pathOptions={{ color: warned.has(s.station_id) ? '#111827' : '#fff', weight: warned.has(s.station_id) ? 3 : 1.5, fillColor: colour(s.pm25), fillOpacity: 1 }}>
          <Tooltip>
            <strong>{s.name}</strong><br />
            {s.pm25} µg/m³ now ({s.category}) · average {s.next_24h} over the next 24 h
            {s.top_source && <><br />Strongest local pattern: {s.top_source.source.toLowerCase()} ({s.top_source.ugm3} µg/m³){s.top_source.direction ? `, high readings tend to come with wind from the ${s.top_source.direction.direction}` : ''}</>}
          </Tooltip>
        </CircleMarker>
      ))}
      {data.inspections.map((s) => (
        <Marker key={s.site_key} position={[s.lat, s.lon]} icon={numberIcon(s.rank, selected === s.site_key)}
          title={`${s.rank}. ${s.name}`} eventHandlers={{ click: () => onSelect(s.site_key) }}>
          <Tooltip><strong>{s.rank}. {s.name}</strong><br />{s.source} · {s.ward}</Tooltip>
        </Marker>
      ))}
    </MapContainer>
  );
}

function WarningSkill({ data }) {
  const rows = [];
  const add = (label, score) => score && rows.push({ label, score });
  const { poor, very_poor: veryPoor, severe } = data.warning_skill;
  add('Poor watch', poor?.warning_model);
  add('same, if today repeats yesterday', poor?.repeat_yesterday);
  add('Very poor watch', veryPoor?.warning_model);
  add('same, if today repeats yesterday', veryPoor?.repeat_yesterday);
  add('Severe watch', severe?.warning_model);
  add('Severe warning', severe?.firm_warning);
  add('severe, if today repeats yesterday', severe?.repeat_yesterday);
  if (!rows.length) return null;
  const [from, to] = data.warning_period;
  return (
    <details>
      <summary>How often are these right?</summary>
      <table className="skill">
        <thead><tr><th>Station-days{from && `, ${day(from)} to ${day(to)}`}</th><th>Bad days caught</th><th>Alerts that were false</th><th>New episodes caught</th></tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className={r.label.includes('yesterday') ? 'compare' : ''}>
              <td>{r.label}</td><td>{r.score.caught_pct}%</td><td>{r.score.false_alarm_pct}%</td><td>{r.score.new_caught_pct}%</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="quiet">A “new episode” is a bad day that follows a day that was not bad.</p>
    </details>
  );
}

function Warnings({ data, advisories, language, setLanguage }) {
  const limit = data.warning_levels.includes('poor') ? 90 : 120;
  const silent = data.now.stations_reporting === 0;
  return (
    <section className="card">
      <h2>1. What is coming <span>next 24 hours</span></h2>
      {data.warning_levels.length === 0
        ? <p className="quiet">No warning model for this city: there were too few bad days to learn from. This is not an all-clear.</p>
        : silent ? <p className="quiet">No monitor reported in this hour. This is not an all-clear.</p>
        : data.warnings.length === 0 && <p className="quiet">No monitor has a high enough chance of a day averaging above {limit} µg/m³ to raise an alert.</p>}
      <ul className="list">
        {data.warnings.slice(0, 6).map((w) => (
          <li key={w.station_id}>
            <span className={`tag ${w.level}`}>{w.level === 'severe' ? (w.firm ? 'Severe warning' : 'Severe watch') : w.level === 'poor' ? 'Poor watch' : 'Very poor watch'}</span>
            <strong>{w.station}</strong>
            <div className="quiet">{w.ward} · forecast average {w.forecast_next_24h} µg/m³ · {w.level === 'poor'
              ? `chance of a day above 90: ${pct(w.chance_poor)}`
              : `chance of a day above 120: ${pct(w.chance_very_poor)}, above 250: ${pct(w.chance_severe)}`}</div>
          </li>
        ))}
      </ul>
      {data.warnings.length > 6 && <p className="quiet">and {data.warnings.length - 6} more monitors.</p>}
      {data.warning_levels.length > 0 && <p className="note">A <strong>watch</strong> means get ready: it is raised early and is often false. A severe <strong>warning</strong> means a 50% chance or more.</p>}
      <WarningSkill data={data} />
      {advisories?.items?.length > 0 && (
        <details>
          <summary>Advice to send residents</summary>
          <select value={language} onChange={(e) => setLanguage(e.target.value)} aria-label="Advisory language">
            {Object.entries(advisories.languages).map(([code, name]) => <option key={code} value={code}>{name}</option>)}
          </select>
          {advisories.items.slice(0, 3).map((a) => (
            <p key={a.station_id} dir={advisories.language === 'ur' ? 'rtl' : 'ltr'} lang={advisories.language} className="advisory">
              <strong>{a.ward} · {a.category_local}</strong><br />{a.message} {a.for_groups.join(' ')}
            </p>
          ))}
          <p className="note">Fixed messages chosen by category. The translations have not been reviewed by native speakers.</p>
        </details>
      )}
    </section>
  );
}

function Sources({ data }) {
  const rows = data.sources.filter((r) => r.ugm3 > 0 || r.flag === 'Not detected');
  const max = Math.max(...rows.map((r) => r.ugm3), 1);
  const { inflow, wind } = data;
  return (
    <section className="card">
      <h2>2. Why <span>pollutant patterns at the monitors at this hour</span></h2>
      {rows.length === 0 && <p className="quiet">No source model for this city yet.</p>}
      {rows.map((r) => (
        <div className="source" key={r.key}>
          <div className="row">
            <span>{r.source}{r.flag && <em className="flag">{r.flag}</em>}</span>
            <span><strong>{r.ugm3}</strong> µg/m³</span>
          </div>
          <div className="bar" aria-hidden="true"><i style={{ width: `${(100 * r.ugm3) / max}%`, background: r.key === 'regional' ? '#64748b' : '#2563eb' }} /></div>
          {r.key !== 'regional' && r.key !== 'other' && r.flag !== 'Not detected' && <div className="quiet">{r.low}–{r.high} when the model is refitted on resampled days</div>}
        </div>
      ))}
      <p className="quiet">
        Wind {wind.calm ? 'calm' : `from the ${wind.from} at ${wind.speed_ms} m/s`}
        {inflow.upwind_pm25 != null && ` · monitors upwind of the city: ${inflow.upwind_pm25} µg/m³`}
        {inflow.fire_power_mw > 0 && ` · fires seen by satellite in Punjab and Haryana: ${inflow.fire_power_mw.toLocaleString('en-IN')} MW of heat on the latest pass`}
      </p>
      {rows.length > 0 && (
        <p className="note">
          Read these as leads, not measured amounts from each source.
          {data.source_explained_pct != null && ` The patterns account for only about ${Math.round(data.source_explained_pct)}% of the variation in local PM2.5.`}
          {' '}“City-wide background” is what the cleanest monitors also record.
        </p>
      )}
    </section>
  );
}

function Inspections({ data, selected, onSelect, onOpen, busy }) {
  return (
    <section className="card">
      <h2>3. Where to send someone <span>fires seen by satellite, then mapped sites near a monitor showing their pattern</span></h2>
      {data.inspections.length === 0 && <p className="quiet">No mapped site is close to a monitor showing a pattern right now.</p>}
      <ol className="list sites">
        {data.inspections.map((s) => (
          <li key={s.site_key} className={selected === s.site_key ? 'selected' : ''}>
            <div className="row">
              <button className="name" onClick={() => onSelect(s.site_key)} aria-pressed={selected === s.site_key}>{s.rank}. {s.name}</button>
              {s.case_id
                ? <span className="tag case">Case {s.case_id}</span>
                : <button disabled={busy} onClick={() => onOpen(s)} aria-label={`Open a case for ${s.name}`}>Open case</button>}
            </div>
            <div className="quiet">{s.ward} · {s.kind === 'fire'
              ? `satellite detection on ${day(s.evidence.satellite_date)}, ${s.evidence.fire_power_mw} MW of heat`
              : `${s.source.toLowerCase()} pattern: ${s.evidence.source_ugm3} µg/m³ at the ${s.evidence.monitor} monitor, ${s.evidence.monitor_distance_km} km away${s.evidence.monitor_is_downwind ? ' and downwind' : ''}`} · {s.evidence.schools_hospitals_within_500m} schools or hospitals within 500 m</div>
            <div>{s.action}.</div>
            {s.unconfirmed_sign && <div className="quiet">Weak lead: the coal and heavy fuel pattern {data.industry_sign_checked ? 'does not agree with the emission inventory' : 'has not been checked against an emission inventory in this city'}, so it is listed after the others.</div>}
          </li>
        ))}
      </ol>
      <p className="note">Order: fires first; then stronger pattern, closer and downwind monitor, and more schools or hospitals nearby. Sites come from OpenStreetMap, not a permit register. A listing is a lead, not proof.</p>
    </section>
  );
}

const hours = (m) => (m?.median_hours == null ? '—' : m.median_hours < 1 ? `${Math.round(m.median_hours * 60)} min` : `${m.median_hours} h`);

function CaseRow({ c, onStep, onNote, busy }) {
  const [assignee, setAssignee] = useState('');
  // nothing is preselected: a result is only recorded if someone chose it
  const [outcome, setOutcome] = useState('');
  return (
    <tr>
      <td>{c.id}</td>
      <td>{c.site.name}<div className="quiet">{c.site.ward} · {c.site.source}</div></td>
      <td><span className={`tag ${c.status}`}>{c.status}</span>{c.assignee && <div className="quiet">{c.assignee}</div>}{c.outcome && <div className="quiet">{c.outcome}</div>}</td>
      <td>
        {c.status === 'open' && (
          <span className="step">
            <input value={assignee} onChange={(e) => setAssignee(e.target.value)} placeholder="Officer name" aria-label={`Officer for case ${c.id}`} maxLength={80} />
            <button disabled={busy || !assignee.trim()} onClick={() => onStep(c.id, { status: 'assigned', assignee })}>Assign</button>
          </span>
        )}
        {c.status === 'assigned' && <button disabled={busy} onClick={() => onStep(c.id, { status: 'visited' })}>Mark visited</button>}
        {c.status === 'visited' && (
          <span className="step">
            <select value={outcome} onChange={(e) => setOutcome(e.target.value)} aria-label={`Outcome of case ${c.id}`}>
              <option value="" disabled>Outcome…</option>
              {OUTCOMES.map((o) => <option key={o}>{o}</option>)}
            </select>
            <button disabled={busy || !outcome} onClick={() => onStep(c.id, { status: 'closed', outcome })}>Close case</button>
          </span>
        )}
        <button className="link" onClick={() => onNote(c.id)}>Field note</button>
      </td>
    </tr>
  );
}

function Cases({ data, onStep, onNote, note, onCloseNote, busy }) {
  const m = data.response_times;
  return (
    <section className="card wide">
      <h2>4. What happened <span>open → assigned → visited → closed</span></h2>
      {data.practice_cases && <p className="quiet">Practice mode: the cases you open here are visible only in this browser tab, and are cleared when the server restarts.</p>}
      {m.total > 0 && <p className="quiet">Median time from opening a case: assigned {hours(m.to_assignment)} · visited {hours(m.to_visit)} · closed {hours(m.to_closure)} ({m.total} {m.total === 1 ? 'case' : 'cases'})</p>}
      {data.cases.length === 0 ? <p className="quiet">No cases yet. Use “Open case” on a site above to try the steps.</p> : (
        <div className="scroll">
          <table>
            <thead><tr><th>#</th><th>Site</th><th>Status</th><th>Next step</th></tr></thead>
            <tbody>{data.cases.map((c) => <CaseRow key={c.id} c={c} onStep={onStep} onNote={onNote} busy={busy} />)}</tbody>
          </table>
        </div>
      )}
      {note && (
        <>
          <pre className="fieldnote">{note}</pre>
          <button className="link" onClick={onCloseNote}>Hide note</button>
        </>
      )}
    </section>
  );
}

function Trust({ city }) {
  const evidence = useLatest(`evidence|${city}`, '/api/evidence', { city });
  if (!evidence) return null;
  const holdout = evidence.forecast?.holdout;
  const checks = evidence.sources?.checks || {};
  const grap = evidence.restrictions?.results?.['PM2.5']?.['7']?.summary;
  const bands = holdout?.coverage_90_by_level;
  return (
    <section className="card wide">
      <details>
        <summary>How far to trust this screen</summary>
        {holdout && (
          <>
            <h3>Forecast error, {day(holdout.start)} to {day(holdout.end)} (RMSE, µg/m³; lower is better)</h3>
            <p className="quiet">These months were not used to fit the forecaster, but were looked at more than once while it was developed.</p>
            <div className="scroll">
              <table>
                <thead><tr><th>Method</th>{['1', '24', '48', '72', 'all'].map((h) => <th key={h}>{h === 'all' ? 'All' : `+${h} h`}</th>)}</tr></thead>
                <tbody>{Object.entries(holdout.rmse).map(([name, v]) => (
                  <tr key={name} className={name === 'Station model' ? 'ours' : ''}><td>{name}</td>{['1', '24', '48', '72', 'all'].map((h) => <td key={h}>{v[h]}</td>)}</tr>
                ))}</tbody>
              </table>
            </div>
            {bands && <p className="quiet">The 90% band held {bands.all}% of readings overall, {bands.above_120}% of readings above 120 and {bands.above_250}% of readings above 250.</p>}
          </>
        )}
        {Object.keys(checks).length > 0 && (
          <>
            <h3>Checks on the pollutant patterns</h3>
            <ul>
              {checks.held_out_variation_explained_pct != null && <li>They account for {checks.held_out_variation_explained_pct}% of the variation in local PM2.5 on days held out from fitting.</li>}
              {checks.traffic_rush_hour_vs_midday && <li>The traffic pattern is {checks.traffic_rush_hour_vs_midday}× stronger at rush hour than in the early afternoon.</li>}
              {checks.dust_april_june_vs_july_september && <li>The dust pattern is {checks.dust_april_june_vs_july_september}× stronger in April to June than in the monsoon.</li>}
              {checks.traffic_rank_correlation_with_inventory != null && <li>Agreement with the HTAP emission inventory (rank correlation, 1 is perfect): traffic {checks.traffic_rank_correlation_with_inventory}, coal and heavy fuel {checks.industry_rank_correlation_with_inventory}.</li>}
            </ul>
          </>
        )}
        {grap && (
          <>
            <h3>Did past restrictions lower PM2.5?</h3>
            <p className="quiet">Construction bans and GRAP Stage III/IV, winters {evidence.restrictions.winters}. Seven days after against seven before, compared with places outside the capital region, with weather removed.</p>
            <ul>
              {Object.entries(grap).map(([action, s]) => (
                <li key={action}>
                  When {action} ({s.events} times): {s.mean_change_pct > 0 ? '+' : ''}{s.mean_change_pct}%, {s.p_value < 0.05 ? 'a clear difference' : 'no clear difference from ordinary dates'} (p = {s.p_value}). Only a change of about {Math.abs(s.smallest_detectable_change_pct)}% or more would have shown up.
                </li>
              ))}
            </ul>
            <p className="quiet">This is too little evidence to say that the restrictions work, or that they do not.</p>
          </>
        )}
      </details>
    </section>
  );
}

export default function Officer() {
  const [city, setCity] = useState('delhi');
  const [time, setTime] = useState('2026-11-08T08:00');
  const [version, setVersion] = useState(0); // bumped after a case changes
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState(null);
  const [selected, setSelected] = useState(null);
  const [station, setStation] = useState(null);
  const [layer, setLayer] = useState('off');
  const [language, setLanguage] = useState('hi');
  const [note, setNote] = useState(null);

  const { data, error, waiting, updating } = useScreen(city, time, version);
  // asked for once the server has answered, and kept while another city loads
  const [started, setStarted] = useState(false);
  if (data && !started) setStarted(true);
  const cities = useLatest('cities', started ? '/api/cities' : null)?.filter((c) => c.ready) || [];
  const advisories = useLatest(`adv|${city}|${time}|${language}`, data ? '/api/officer/advisories' : null, { city, timestamp: time, language }, `${city}|${time}`);
  const grid = useLatest(`grid|${city}|${time}|${layer}`, layer === 'off' ? null : '/api/officer/grid', { city, timestamp: time, hours: Number(layer) })?.cells || [];

  const reset = () => { setNote(null); setSelected(null); setStation(null); setActionError(null); };

  const act = async (request) => {
    setBusy(true);
    setActionError(null);
    try {
      await request();
      setVersion((v) => v + 1);
    } catch (first) {
      let failed = first;
      // a team's own server asks for its write token; it is kept for this tab only
      if (first.response?.status === 401) {
        const token = window.prompt('This server needs its write token to change cases:');
        if (token) {
          sessionStorage.setItem('airward-token', token.trim());
          try {
            await request();
            setVersion((v) => v + 1);
            return;
          } catch (second) {
            sessionStorage.removeItem('airward-token');
            failed = second;
          }
        }
      }
      setActionError(detail(failed, 'That change could not be saved.'));
    } finally {
      setBusy(false);
    }
  };
  const openCase = (site) => act(() => api.post('/api/cases', { city, site_key: site.site_key, timestamp: data.issued_at }));
  const step = (id, body) => act(() => api.patch(`/api/cases/${id}`, body));
  const showNote = (id) => api.get(`/api/cases/${id}/note`).then((r) => setNote(r.data.note)).catch((e) => setActionError(detail(e, 'The note could not be loaded.')));

  const centre = cities.find((c) => c.key === city)?.centre || (city === 'mumbai' ? [19.076, 72.8777] : [28.6139, 77.209]);
  const chartStation = station ?? data?.warnings[0]?.station_id;
  // before this date the models had been fitted or calibrated on what the screen is replaying
  const inSample = data?.warning_period?.[0] != null && data.issued_at < data.warning_period[0];

  return (
    <div className="officer">
      <header>
        <div>
          <h1>AirWard <span>· ET AI Hackathon 2.0</span></h1>
          {data && <p>{data.city_name}: typical monitor {data.now.median_pm25 ?? '—'} µg/m³ PM2.5 · {data.now.category || 'no data'} · {data.now.stations_reporting} monitors reporting</p>}
        </div>
        <div className="controls">
          <label>City
            <select value={city} onChange={(e) => { setCity(e.target.value); reset(); }}>
              {(cities.length ? cities : [{ key: 'delhi', name: 'Delhi' }]).map((c) => <option key={c.key} value={c.key}>{c.name}</option>)}
            </select>
          </label>
          <label>Replay time (IST)
            <input type="datetime-local" value={time} step="3600" min={data?.data_range?.[0]?.slice(0, 16)} max={data?.data_range?.[1]?.slice(0, 16)}
              onChange={(e) => { if (e.target.value) { setTime(e.target.value); reset(); } }}
              // show the hour actually on screen if the one typed was outside the record
              onBlur={() => { if (data && !updating && !error) setTime(data.issued_at.slice(0, 16)); }} />
          </label>
          <label>1 km map layer
            <select value={layer} onChange={(e) => setLayer(e.target.value)}>
              <option value="off">Off</option><option value="0">Now</option><option value="24">+24 h</option><option value="48">+48 h</option><option value="72">+72 h</option>
            </select>
          </label>
        </div>
      </header>

      <p className="banner">
        <strong>Replay, not a live feed.</strong> {data ? `Showing what could be known on ${when(data.issued_at)} IST, from recorded data.` : 'The screen replays recorded data.'}
        {inSample && <strong> The models were fitted or calibrated on this period, so forecasts and alerts here look better than they would in real use. Dates from {day(data.warning_period[0])} give a fairer picture.</strong>}
        {data?.now.stations_reporting > 0 && data.now.stations_reporting < 5 && <strong> Only {data.now.stations_reporting} {data.now.stations_reporting === 1 ? 'monitor' : 'monitors'} reported in this hour, so the picture is very incomplete.</strong>}
        {' '}It helps a ward officer see where a bad day is coming, where to send someone, and what they found.
        {updating && <span role="status"> Updating…</span>}
      </p>

      {(error || actionError) && <div className="error" role="alert">{error || actionError}</div>}
      {!data && !error && (
        <p className="loading" role="status">{waiting ? 'The server is starting. After a quiet spell this can take up to a minute.' : 'Loading monitor readings and forecasts…'}</p>
      )}
      {data && (
        <main className={updating ? 'stale' : ''}>
          <div className="column">
            <Warnings data={data} advisories={advisories} language={language} setLanguage={setLanguage} />
            <Sources data={data} />
          </div>
          <div className="column">
            <CityMap centre={centre} data={data} grid={grid} selected={selected} onSelect={setSelected} onStation={setStation} />
            <p className="quiet legend">PM2.5 µg/m³:{BANDS.map(([limit, name, shade], i) => (
              <span key={name}><i style={{ background: shade }} />{name} {limit === Infinity ? `above ${BANDS[i - 1][0]}` : `up to ${limit}`}</span>
            ))}
              <br />Dots are monitors (black ring: alert). Numbers are sites to inspect. The 1 km layer is estimated between monitors, not measured
              {data.local_map_detail ? '.' : '; here it shows only the city average, because monitors do not predict their neighbours better than that.'}
            </p>
            <ForecastChart city={city} time={time} stations={data.stations} station={chartStation} onStation={setStation} />
          </div>
          <div className="column">
            <Inspections data={data} selected={selected} onSelect={setSelected} onOpen={openCase} busy={busy || updating} />
          </div>
          <Cases data={data} onStep={step} onNote={showNote} note={note} onCloseNote={() => setNote(null)} busy={busy || updating} />
          <Trust city={city} />
        </main>
      )}
      <footer>
        Data: CPCB and state monitors via OpenAQ · weather, CAMS and ERA5 (Copernicus) via Open-Meteo, CC BY 4.0 · fires: NASA FIRMS and NOAA-20 VIIRS ·
        map and sites © OpenStreetMap contributors · ward boundaries: DataMeet · <a href={REPOSITORY}>code and methods</a>
      </footer>
    </div>
  );
}
