# Data: what it is, where it comes from, and its limits

All of it is public and none of it needs a key. The repository holds a **snapshot**: the app replays it
and does not fetch anything while running.

## Sources and terms

| Data | What it is | From | Terms | Files |
|---|---|---|---|---|
| PM2.5, PM10, NO, NO₂, SO₂, CO, wind at monitors | Ground measurements by CPCB and state boards | [OpenAQ](https://openaq.org) public archive | The original publisher's; this repository grants no rights in them | `data/stations/`, `data/cities/mumbai/`, `data/past/` |
| Weather, weather forecasts as issued, CAMS PM | Model output (ERA5 reanalysis, forecast and CAMS models), **not measurements** | [Open-Meteo](https://open-meteo.com) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Contains modified Copernicus Climate Change Service and Atmosphere Monitoring Service information | `weather_*.csv`, `openmeteo_aq_*.csv`, `forecast_weather.csv.gz` |
| Fire detections, 2025 | Satellite **detections** (VIIRS on NOAA-20), not images | [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov) country files | Open; we acknowledge the use of data from NASA's FIRMS, part of ESDIS | `fires_daily.csv`, `fire_points.csv` |
| Fire detections, 2026 | The same instrument's active-fire product | NOAA open data, `noaa-nesdis-n20-pds` | US government open data | the same two files |
| Roads, sites, schools, hospitals | Volunteer-mapped features | [OpenStreetMap](https://www.openstreetmap.org/copyright) | © OpenStreetMap contributors, [ODbL](https://opendatacommons.org/licenses/odbl/) | `data/cities/`, `enforcement_sites.csv` |
| Ward boundaries, Delhi and Mumbai | Polygons | [DataMeet Municipal Spatial Data](https://github.com/datameet/Municipal_Spatial_Data) | [CC BY-SA 2.5 India](https://creativecommons.org/licenses/by-sa/2.5/in/); the Mumbai set was made by DataMeet's Pune chapter | `data/geo/` |
| Emission inventory (used only as a check) | Modelled emissions on a 0.1° grid, 2020 | [HTAP v3.2](https://zenodo.org/records/17086684) | CC BY 4.0 | `data/inventory/` |
| Restriction orders | Dates when construction bans and GRAP stages began and ended | CAQM and court orders as reported; each row links its source | — | `data/grap/*_orders.csv` |

## Coverage

| City | Monitors used | Readings | Older winters, for training only |
|---|---|---|---|
| Delhi and nearby | 49 | 1 Feb 2025 to 26 Dec 2026, hourly | 2018 to 2022 |
| Mumbai | 28 | 1 Feb 2025 to 26 Dec 2026, hourly | 2018 to 2022 |

There is no live refresh. Extending the snapshot needs code changes as well as downloads: the end dates in
`fetch_measurements.py` and `fetch_fires.py` and the training split dates are fixed.

**Gaps.** Between 23 July and 26 December 2026 (3,768 hours), fewer than five monitors report in 331 hours
for Delhi and 336 for Mumbai; Mumbai has 330 hours with none at all. Most of the last 48 hours of the
snapshot have one Delhi monitor and no Mumbai monitor, so the screen offers replay times only up to the last
hour with at least five.

## Cleaning

- Sub-hourly readings become hourly means labelled by the hour **ending** them, so a value stamped *t*
  uses only readings available at *t*.
- A sensor repeating one value for 24 hours is treated as broken and dropped. This is applied to the whole
  series, so a live system would catch it up to a day later than this replay does.
- A station is used if it reports at least half of all hours. This is decided over the whole period.
- A reading up to 3 hours old may stand in for a missing one when a forecast is issued.

## Satellite fire data

- Only the early-afternoon pass is used. A day's total counts from 17:00 IST that day, so a replayed
  morning never sees that afternoon's fires.
- Months outside crop-residue burning (January to March, June to September) are **not looked at** and are
  stored as zero.
- A day with no satellite file over the region is left out (unknown), not written as zero.
- On 1–20 November 2025 the NOAA and FIRMS versions agree closely (3,026 against 2,989 detections,
  daily correlation 0.996), which is why 2026 can use NOAA's files.
- A clouded or missed fire is not detected, and a detection does not say what was burning.

## What is *not* here

No satellite imagery, aerosol optical depth or satellite pollutant columns; no traffic counts; no permit
register; no health records; no live feed.
