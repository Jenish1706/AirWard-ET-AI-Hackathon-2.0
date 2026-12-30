# Source split against published Delhi studies

Checked 30 December 2026. Our figures come from `python experiments/compare_sources.py`.

**This is not like for like.** The studies estimate where all of Delhi's PM2.5
comes from, including particles formed in the air and pollution blown in. The
app only splits the part a monitor reads above the city's cleanest sites at the
same hour. The rest (about 62% on average) is "city-wide background", and part of
the local excess is left as "cause not identified", so most PM2.5 gets no source
name at all. So only the order of sources and the change between seasons can
be compared, not the percentages.

| Source (share of PM2.5) | TERI-ARAI 2018, winter | IIT Kanpur 2015, winter | IIT Kanpur 2015, summer | This app, winter | This app, summer |
|---|---|---|---|---|---|
| Transport | 28% | 25% | not reported in the source used | 7.5% | 7.0% |
| Industry / coal | 30% | not reported | 26% (coal and fly ash) | 1.3% | 3.6% |
| Dust | 17% | not reported | 27% | 2.5% | 5.4% |
| Biomass burning | 14–23% (both seasons pooled) | 26% | not reported | 2.6% | 4.6% |
| Local, cause not identified | — | — | — | 24% | 18% |
| City-wide background | — | — | — | 62% | 62% |
| Formed in the air (secondary) | not separate | 30% | not reported | not measured | not measured |

Sources: [TERI press release, August 2018](https://teriin.org/press-release/strong-policies-needed-clean-delhi-ncr-air-2025-arai-teri-report)
(the full report was too large to read, so summer sector figures are missing);
[IIT Kanpur figures as reported by PTI/ThePrint](https://theprint.in/india/delhi-govt-cites-2015-study-says-vehicular-emissions-open-burning-dust-major-pollution-sources/3134927/)
(press account, not the report itself).

## What matches

- Traffic is the largest source the app names in winter (54% of named), and
  both studies put transport among the largest.
- Dust takes about twice the share in summer as in winter, in line with soil and
  road dust leading IIT Kanpur's summer split.

## What does not

- **Industry and coal are far too low.** The studies give them a quarter or more;
  the SO₂ sign gives 1.3–3.6%. It also fails to follow the emission inventory
  (rank correlation 0.06). For this reason SO₂ leads are now listed after all
  other inspection leads and marked as weak.
- **Burning takes a smaller share in winter than in summer**, although the
  studies put biomass high in winter. Smoke that covers the whole city is counted
  as background, so only nearby fires show up here.

## What this supports

The split says which fingerprint is raised near a monitor at that hour. It does
not say what share of Delhi's pollution each source causes, and no accuracy
figure can be claimed for it. A real test needs chemical analysis of air
samples.
