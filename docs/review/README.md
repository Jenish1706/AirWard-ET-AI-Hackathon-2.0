# Outside review: what to send and what to ask

None of these checks has been done yet. They need people outside the team.

## Translations (one native speaker per language)

Send `translation_<code>.csv`: `hi` Hindi, `pa` Punjabi, `ur` Urdu, `bn` Bengali, `ta` Tamil, `kn` Kannada.

> These are air-pollution health messages that may be shown to the public. For each line, is the
> translation correct, natural and easy to understand? If not, please write how you would say it.

Put corrections into `backend/core/advisory.py`. Health advice in any language, including English,
should also be checked by a health authority before real use.

## Inspection ranking (an air quality or enforcement expert)

Send `inspection_rating.csv` only. The system's own order is written to a key file beside it, which is kept
out of the repository (`.gitignore`) and must not be sent: it would tell the reviewer what to say.

> Each row is a place our system suggested for a field visit, with the evidence an officer would see.
> Rows from the same time are in random order. How worthwhile is it to send someone, from 1 to 5?
> Please note anything that could not be a pollution source.

Then run `python experiments/score_reviews.py <filled sheet>`. If the system's top two are not rated
higher than its others, the ranking adds nothing and should be changed. With one reviewer and a few
dozen rows this is a first check, not proof.

## Response time

This needs officers using the case log. It cannot be measured from replayed data, and no numbers are claimed.

To rebuild the sheets and the key: `python experiments/make_review_packs.py`
