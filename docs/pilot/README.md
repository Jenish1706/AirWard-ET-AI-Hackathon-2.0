# Trying the case log with real people

Nothing here has been run yet. No response times are claimed until it has.

## A. Ward pilot (the real test, about four weeks)

**Who:** one ward or zone office with two or three field officers.

**Ask them first, before showing the tool:** for their last 20 air-pollution complaints, when each was
received and when someone visited. This is the baseline. Without it a faster time means nothing.

**Each working day:** an officer opens the screen in the morning, picks up to three leads, and records
assigned, visited and closed in the log as each happens, with the outcome.

**Report at the end:**

| Measure | Where it comes from |
|---|---|
| Median hours from raising a case to a visit, against the baseline | Case log (shown in section 4 of the screen) |
| Share of visits that found a violation, for leads from the list and for complaints | Outcome field |
| Leads the officers rejected without visiting, and why | Notes kept by the officer |

The data must be live for this. The screen currently replays an archive, so a live monitor feed is needed first.

## B. Usability test (if a pilot is not possible before submission)

Three to five people who have not seen the screen. Read each task aloud, do not help, and time it.
This shows whether the screen is understandable. It does **not** measure response time, and must be
reported as a usability test.

| # | Task | Done when |
|---|---|---|
| 1 | Which area is expected to have the worst day tomorrow? | Names a warned station or ward |
| 2 | Is that a warning you would act on, or a watch? | Answers correctly and says what differs |
| 3 | Where would you send someone first, and why? | Names a site and its evidence |
| 4 | Open a case for it, assign it to yourself and mark it visited | Status shows visited |
| 5 | How much would you trust the list of sources? | Says they are leads, or mentions the unidentified share or a flag |

Record results in `usability_results.csv`.

## Draft request to a ward office

> Subject: Request to try an air-pollution inspection tool in one ward
>
> We are a student team that has built a screen suggesting where field officers might inspect, using
> public monitor readings and satellite fire detections. It is a prototype and has not been used in the field.
> Would your office be willing to try it in one ward for a few weeks? We would need one officer as a contact,
> and the dates of recent complaints and visits to compare against. We can show it in 20 minutes.
