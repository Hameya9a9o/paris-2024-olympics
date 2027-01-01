# Video demo script (about 6 minutes)

Split the parts between team members. Lines in quotes are suggestions: say them in your own words.

| Time | On screen | Say |
|---|---|---|
| 0:00 | App, Overview | "We built a Paris 2024 application: a dashboard, a medal predictor, and W&B tracking." Introduce the team. |
| 0:30 | Overview, then filter on France | "The filters at the top update every analysis tab." Show the KPIs, donut and top 10 changing. |
| 1:15 | World and continents | Hover the map, click into a continent in the treemap, compare three countries. |
| 2:00 | Athletes | Search an athlete, read the card, switch violin to box, comment on one sport's age range. |
| 2:40 | Schedule and venues | Show all days, pick one day, hover a venue. |
| 3:15 | Medal predictor | Enter an athlete. Read the probability, the confidence and the top two reasons. Change the country and compare. |
| 4:00 | About the model | "We group by country and sport so team-mates are never split between training and test." Show calibration. State the limits. |
| 4:40 | W&B project | Compare runs, show a loss curve, open the dataset and model artifacts. |
| 5:30 | Monitoring tab, then the W&B inference run | Make a prediction, vote, show it arriving. Explain latency and drift. |
| 6:00 | Overview | One thing you learned, one thing you would improve. |

## Questions to prepare

- Why log-loss and not accuracy? Few athletes win a medal, so "nobody wins" would already be very accurate.
- Why group the splits? All players of a team share the same medal.
- What does a PSI above 0.25 mean? Live predictions no longer look like the test set.
- Main weakness? The country medal rate comes from the same Games.
