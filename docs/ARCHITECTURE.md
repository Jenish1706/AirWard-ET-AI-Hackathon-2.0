# Architecture

![Architecture](architecture.png)

## From data to screen

```mermaid
flowchart LR
  subgraph Fetch["experiments/fetch_*.py"]
    A[Monitors] --> S[(data/)]
    B[Weather and forecasts] --> S
    C[Fire detections] --> S
    D[Map and wards] --> S
  end
  subgraph Train["experiments/train_*.py"]
    S --> M[(backend/assets/models)]
    S --> R[docs/station_model_report*.md]
  end
  subgraph Serve["backend (FastAPI)"]
    S --> O[core/officer.py]
    M --> O
    O --> API["/api/…"]
    API --> K[(case log, SQLite)]
  end
  API --> UI[frontend: one React screen]
```

Training is offline and by hand. The server reads the saved files once, then answers from memory.

## Code map

| Path | Job |
|---|---|
| `backend/core/stations.py`, `cities.py` | Load one city's readings, weather, fires and map layers |
| `backend/core/geo.py` | Grid cells, road sampling, ward polygons |
| `backend/forecast/station_model.py` | Features, the forecaster, interpolation, uncertainty bands |
| `backend/forecast/alerts.py` | Next-24-hour warnings |
| `backend/forecast/source_signals.py` | Pollutant-pattern split with resampling ranges |
| `backend/core/officer.py` | Assembles the screen and ranks inspections |
| `backend/core/cases.py` | Case steps and response times |
| `backend/api/` | Routes, write protection, health check |
| `frontend/src/` | `Officer.jsx` (the screen), `ForecastChart.jsx`, `api.js` |

## API

Interactive documentation is served at `/api/docs`.

| Route | Returns |
|---|---|
| `GET /api/healthz` | 200 when every city's files are present, else 503 naming what is missing |
| `GET /api/cities` | Cities and whether each is ready |
| `GET /api/officer?city&timestamp` | Everything on the screen for one replay hour |
| `GET /api/officer/forecast?station` | One monitor: past readings, forecast, 90% band, later readings |
| `GET /api/officer/grid?hours` | 1 km cells, now or up to 72 h ahead |
| `GET /api/officer/advisories?language` | Advice text for warned areas |
| `GET /api/evidence` | Accuracy figures and checks |
| `GET/POST /api/cases`, `PATCH /api/cases/{id}`, `GET /api/cases/{id}/note` | The case log |

A time outside the data is moved to the nearest hour available; an unreadable one is refused (422).

## Models

- **Forecaster.** One model for every station and horizon (1 to 72 h) predicts the change from the latest
  reading. Delhi averages a ridge regression, which can extrapolate, with a LightGBM model of the relative
  change; Mumbai uses the LightGBM model alone, chosen on validation. Neither feeds its forecasts back in.
- **Uncertainty.** Split-conformal bands, calibrated on May to mid-July 2026.
- **Warnings.** LightGBM classifiers for the chance that the next 24 hours average above 90 (Mumbai), 120
  or 250 µg/m³.
- **Pollutant patterns.** Monotone LightGBM from four tracers (coarse dust, NO+NO₂, SO₂, excess CO) to the
  local excess of PM2.5. A tracer is credited only with what the prediction loses without it.
- **No physics prior.** An earlier version corrected a box model with LightGBM; it was less accurate and
  was removed. There is no language model anywhere in the system.

## Time rules

- Readings, lags and station averages never come from after the forecast time (tested).
- Weather for the target hour is the forecast issued 1 to 3 days earlier. The weather "now" and CAMS come
  from archives, which a live system would receive with a delay.
- Fires count only after their afternoon pass.
- Source-model constants, its training and wind directions use nothing after the replay period begins or
  after the replay hour.

## Deployment

One Vercel project with two [services](https://vercel.com/docs/services) (`vercel.json`): the React build,
and the API built from the root `Dockerfile` with the data and models inside the image. `/api/*` goes to the
API, everything else to the screen, so both share one address. The container sleeps when unused; the first
request afterwards waits while it starts, and the screen says so.

Answers that depend only on the address (grid, station forecast, advisories, evidence, city list) may be
kept by the CDN for an hour; the screen itself is not cached, because it carries the visitor's own cases.
The API computes each hour's screen once and keeps the last 64.

| Variable | Effect |
|---|---|
| `AIRWARD_PRACTICE_CASES=1` | Public demo: anyone may try the case log and sees only their own tab's cases |
| `AIRWARD_WRITE_TOKEN` | A team's own server: changing cases needs this token |
| `AIRWARD_CASES_DB` | Where the case log is written |
| `AIRWARD_CORS_ORIGINS` | Other web origins allowed to call the API |
| `PORT` | Port the container listens on (default 8000) |

With neither of the first two set, only the computer running the server can change cases.

**Vercel project settings.** Framework preset *Services*, root directory left empty, `PORT=8000` (Vercel
sends container traffic to port 80 unless told otherwise) and `AIRWARD_PRACTICE_CASES=1` for the public
demo. `VITE_API_URL` is not needed: the screen calls its own address.

**Operational limits.** The case log on the public demo is temporary: it is emptied when the container
stops, and two running containers would not share it. Each visitor keeps at most 40 practice cases and the
log 500, the oldest going first. There are no user accounts, request rate limits or
monitoring beyond the platform's logs and `/api/healthz`.
