# AirWard · ET AI Hackathon 2.0

**Air quality forecasting and inspection support for city ward officers.**
Built by Team Neural Navigators for the ET AI Hackathon 2.0, Problem Statement 5.

**[Watch the 2-minute demo](https://airward-india.vercel.app/demo.mp4)** ·
**Live app: <https://airward-india.vercel.app>** · [Architecture](docs/ARCHITECTURE.md) · [Data and licences](docs/DATA.md)

> The demo **replays recorded data** (February 2025 to December 2026). It is not a live feed and has not
> been used in the field. After a quiet spell the server takes up to a minute to wake.

## See the solution

[![Watch the demo: the officer screen, narrated](docs/demo-thumbnail.jpg)](https://airward-india.vercel.app/demo.mp4)

The video walks through one morning in Delhi: the alerts, the advice to residents in two languages, the
likely pattern behind the pollution, where to send an inspector, a practice case from opening to closing,
how accurate the forecasts are, and Mumbai. It has captions and a computer-generated English voice. To try
it yourself, open the [live app](https://airward-india.vercel.app); no sign-in is needed.

## The problem and who it is for

Monitors report air quality as it happens. A ward officer deciding where to send an inspector needs to
know what is coming and where to look first. One screen answers four questions:

1. **What is coming?** PM2.5 forecasts to 72 hours at each monitor, and alerts for the next day.
2. **Why?** Which pollutant pattern (dust, traffic, coal and heavy fuel, burning) is raised right now.
3. **Where to send someone?** Fires a satellite detected, and mapped sites near a monitor showing their pattern.
4. **What happened?** Each case from opening to assignment, visit and result, with every step timed.

**To try it:** pick a replay time (it opens on the morning of 8 November 2026), read the alerts, click a
monitor to see its forecast against what was measured afterwards, open a case for a site, and assign it.
Cases on the public demo are private to your browser tab and temporary.

## What is inside

- **Data:** hourly readings from 49 monitors in and around Delhi and 28 in Mumbai (CPCB, via OpenAQ),
  weather forecasts as issued, ERA5 and CAMS, VIIRS satellite fire detections, OpenStreetMap, ward
  boundaries. [Details and limits](docs/DATA.md).
- **Models:** a forecaster with conformal uncertainty bands (Delhi averages ridge regression and LightGBM;
  Mumbai uses LightGBM alone, which validated better there); LightGBM next-day alert classifiers; a monotone LightGBM split of pollutant patterns. There is no language model, no satellite
  image processing and no atmospheric simulation.
- **App:** FastAPI, React and Leaflet, a SQLite case log; deployed on Vercel.

## Results

Delhi, 23 July to 26 December 2026. **This is a development holdout, not an untouched test set:** those
months were not used to fit or choose the forecaster, but they were looked at more than once while the
project was improved.

**Forecast error** (RMSE, µg/m³; lower is better)

| Method | +1 h | +24 h | +72 h | All seven* |
|---|---|---|---|---|
| **Station model** | **25.1** | **50.3** | **59.0** | **46.7** |
| Linear regression on six obvious inputs | 25.6 | 51.8 | 58.2 | 48.0 |
| Repeat the latest reading | 27.1 | 59.1 | 71.7 | 60.4 |
| CAMS atmospheric model, not bias-corrected | 66.1 | 67.7 | 67.8 | 67.4 |

\*Horizons 1, 3, 6, 12, 24, 48 and 72 hours together.

Read this as: much better than assuming nothing changes, **only about 3% better than a simple linear
regression**, and slightly worse than it at 72 hours. In a winter backtest (November 2025 to February 2026, also
used to choose the design) the error was 71.2 against 93.6 for repeating the latest reading. The LightGBM
half on its own scores slightly better on this holdout (46.3); the blend was chosen on earlier data and is
kept, rather than picking by holdout. Mumbai: 20.1
against 26.2.

**Next-day alerts** (share of monitor-days)

| Alert | Bad days caught | Alerts that were false | New episodes caught |
|---|---|---|---|
| Very poor watch (above 120 µg/m³) | 97% | 32% | 86% |
| *Same, assuming today repeats yesterday* | *80%* | *15%* | *0%* |
| Severe watch (above 250) | 97% | 77% | 92% |
| Severe warning (50% chance or more) | 73% | 47% | 48% |
| *Severe, assuming today repeats yesterday* | *57%* | *41%* | *0%* |

These scores are for one alert a day, issued at 08:00, over all monitors; the screen can be replayed at any
hour and shows alerts only for monitors inside city wards. "Today repeats yesterday" can never catch a new
episode, so its 0% is by definition.

The alerts find far more bad days, including ones that start suddenly, at the price of more false alarms.
Almost all false severe warnings (99%) were still very poor days. Mumbai's "poor" watch catches 92% but 77%
are false, from only 82 bad monitor-days.

**Uncertainty.** Delhi's 90% band held 93% of readings, 91% of those above 120 and 79% above 250.
**Mumbai's bands fail on bad hours:** 90% overall, but only 20% of readings above 120.

## How it was evaluated

| Period | Use |
|---|---|
| To February 2026 (plus 2018–2022) | Fitting; the chosen design is then refitted through April 2026 |
| March–April 2026, and the winter before | Choosing the design |
| May to mid-July 2026 | Calibrating the uncertainty bands |
| 23 July 2026 on | Development holdout |

No reading used by a forecast is later than the time it is made, which a test checks.

The holdout was seen at several stages of the project, and things changed in between:

- the 2018–2022 winters were added for fitting (Delhi's error went from 47.6 to 46.3) and Mumbai grew from
  13 to 28 monitors;
- the alert models were reworked, and Mumbai's alert level was lowered after its holdout results were seen
  (bad days caught went from 77% to 92%, with more false alarms);
- a fault in the fire download, which had left October to December 2026 empty, was fixed and the models
  retrained (Delhi moved from 46.3 to 46.7).

So treat small differences as noise. Replay dates before 23 July 2026 are labelled on screen as fitted or
calibrated data. Full tables: [Delhi](docs/station_model_report.md),
[Mumbai](docs/station_model_report_mumbai.md).

## Against the problem statement

| Asked for | Where it stands |
|---|---|
| Forecast error against persistence | Met at monitors (above). Between monitors the 1 km map is an estimate. Leaving each monitor out in turn, Delhi's scores 42.1 against 43.7 for a plain city average; Mumbai's did no better, so it shows the average |
| Source attribution against emission inventories | Partly. The traffic pattern ranks monitors roughly as the HTAP inventory does (0.52); the coal and heavy fuel one does not (0.06). The patterns explain 17% of local variation. No accuracy figure is claimed ([comparison](docs/attribution_check.md)) |
| Enforcement recommendations | A ranked list with its evidence. Its quality has not been checked by an expert or in the field |
| Advisories and language coverage | Seven languages, fixed messages by category. Translations are not yet reviewed |
| Faster response to signals | Not measured. The case log times each step; no one has used it for real |

## Run it

Needs Python 3.12 (the pinned versions are tested on it) and Node 22 or newer.

```bash
python -m venv backend/venv
backend/venv/Scripts/pip install -r requirements-dev.txt      # Linux/macOS: backend/venv/bin/pip
backend/venv/Scripts/python -m uvicorn api.main:app --app-dir backend --port 8000
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. API documentation is at <http://localhost:8000/api/docs>.

Checks, from the repository root and from `frontend/`:

```bash
backend/venv/Scripts/python -m pytest backend/tests -q
npm run lint && npm run build
```

The same checks run on GitHub for every push.

## Reproduce the models

The data snapshot and trained models are in the repository, so this is only needed to check them. Activate
the environment first: `backend\venv\Scripts\activate` on Windows, `source backend/venv/bin/activate`
elsewhere.

```bash
python experiments/train_station.py --city delhi --holdout     # and --city mumbai
python experiments/train_alerts.py --city delhi                # and mumbai
python experiments/train_sources.py --city delhi               # and mumbai
python experiments/compare_sources.py
python experiments/grap_effects.py
```

To download the data again (public sources, no keys; upstream archives can change):

```bash
python experiments/fetch_stations.py --city delhi --start 2025-02-01 --end 2026-12-26
python experiments/fetch_measurements.py gases --city delhi    # also: upwind, forecasts
python experiments/fetch_fires.py
python experiments/fetch_enforcement_sites.py delhi
python experiments/fetch_past.py --city delhi                  # 2018-2022; also --fires
```

The road, school and hospital layers came from `python -m sources.osm_overpass <city> <layer>`, which writes
to `data/raw/`; the files used are kept in `data/cities/`.

## Deploy

`vercel.json` deploys the screen and the API (from the `Dockerfile`) as two services of one Vercel project.
The project needs `PORT=8000` and, for a public demo, `AIRWARD_PRACTICE_CASES=1`; see
[Architecture](docs/ARCHITECTURE.md#deployment). The API image (no screen) also runs anywhere else:

```bash
docker build -t airward .
docker run -p 8000:8000 -e AIRWARD_PRACTICE_CASES=1 airward
```

## Limits

- Replay only. A live monitor feed and a scheduled refresh do not exist yet.
- The archive has gaps. In about 9% of Delhi's holdout hours fewer than five monitors report, Mumbai has
  whole hours with none, and the last two days of the snapshot are nearly empty. The screen says so.
- Pollutant patterns are leads, not chemical measurements of where PM2.5 comes from.
- Past construction bans show no clear effect in either direction: there were too few events to tell.
- Inspection sites come from OpenStreetMap, mostly unnamed, not a permit register. A register can be added
  as `data/registry/<city>.csv` (`name,kind,lat,lon,permit_id`).
- Weather "now" comes from reanalysis, which would arrive late in live use.
- Nothing has been reviewed by an air quality expert or a native speaker yet
  ([review sheets](docs/review/README.md)), and no officer has used it ([pilot plan](docs/pilot/README.md)).

## Layout

```
backend/       API, models at serving time, tests, saved models
frontend/      the officer screen
experiments/   data download, training, checks
sources/       small download helpers
data/          the data snapshot
docs/          architecture, data, reports, review and pilot material
```

## Credits and licences

Data sources keep their own terms: see [docs/DATA.md](docs/DATA.md). No licence has been chosen for the
code, so it may be read but not reused without the team's permission.
