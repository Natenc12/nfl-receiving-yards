[Project](../README.md) · [Team study](study.md) · [Reproduction guide](reproduce.md)

# Study inputs

Refitting the models requires two prepared CSVs kept outside Git. The [weekly replay](confidence.md) and [demo](../examples/one_forecast.ipynb) run without them. The [worked example](study.md#three-decisions-from-one-forecast) from the original study describes one offer. The results files contain aggregate counts and scores.

The team rebuilt both input files byte for byte from cached sources. A fresh download may reflect later corrections, and the upstream archives alone omit our checks on trades, releases and absences.

Both tables use one row per receiver and game. Join on `game_id`, `team` and `player_id`. Keep the original row order because it breaks ties among equally close forecasts.

## Wednesday forecasts

**`receiving-yards-model-inputs.csv` · 14,566 rows**

We reconstructed each Wednesday using games completed through Tuesday night, Eastern time. We combined [nflverse schedules](https://github.com/nflverse/nflverse-data/releases/tag/schedules), [player statistics](https://github.com/nflverse/nflverse-data/releases/tag/stats_player) and [team totals](https://github.com/nflverse/nflverse-data/releases/tag/stats_team) with roster, transaction and [snap records](https://github.com/nflverse/nflverse-data/releases/tag/snap_counts). This is a historical reconstruction. Later stat corrections and incomplete transaction timestamps can affect what we infer was available on Wednesday.

1. Require at least one target as a wide receiver in each of the team's previous three regular-season games that season. A trade restarts the count. A dropped pass counts as a target.
2. Average team points, targets from that team and opponent points allowed over each team's previous 17 games, crossing seasons as needed. Keep the last three receiving totals oldest first and the receiver's season average over verified appearances for that team.
3. Check participation separately. A player who appears without a catch gets zero yards. Exclude unverified outcomes from yardage scoring, preserving those 2025 rows with blank yardage for offer matching. We excluded 19 development cases whose target histories failed team-total checks.

| Years | `split` | Rows | Use |
|---|---|---:|---|
| 2013–20 | `fit` | 8,712 | Train |
| 2021–22 | `validation` | 2,264 | Select inputs and estimate uncertainty |
| 2023–25 | `test` | 3,499 | Score yardage after refitting through 2022 |
| 2025 | `pilot_only` | 91 | Forecast without a verified outcome |

Keep `season`, `week`, `forecast_date`, player name and opponent with the join keys. Never use `split` or the current game's `receiving_yards` as predictors. Match offers against **all 1,190 eligible 2025 rows**. Filtering to verified appearances first would reveal who played.

## A timing check that caught a bad shortcut

Can we get last game’s yards by shifting each receiver’s rows back one week? I checked 11,162 pairs of adjacent week numbers with the same receiver, team and season and a known earlier outcome. That shortcut disagreed with the three-game history 12 times. All 12 involved the same six Ravens and Steelers receivers.

| Wednesday forecast | What the schedule says | What belongs in the history |
|---|---|---|
| December 2, 2020 | The [postponed Week 12 game](https://www.nfl.com/news/ravens-steelers-game-on-wednesday-maurkice-pouncey-on-covid-list) kicked off that afternoon. | Keep the earlier history. The Tuesday cutoff had already passed. |
| December 9, 2020 | Both teams had also played their Week 13 games, on Monday and Tuesday. | Advance by two games. |

Using the week number alone would have put a future result into six forecasts. The prepared inputs used the actual calendar and handled both Wednesdays correctly.

For this review I recalculated the seven predictors on all 14,566 supplied rows from cached schedules, player and team statistics, snaps and roster records. I matched every feature and each recorded yard total or blank. The check used the original participation rules, including the documented exception for Victor Cruz’s 2016 Week 3 appearance. It accepts the team’s list of eligible rows. It cannot establish whether the historical feeds included later corrections.

[Schedule reference](https://github.com/nflverse/nfldata/blob/1439c6253b0de5f8c378e21a382dbf606c6166d1/data/games.csv) · [Model input checks](../receiving_yards/forecast.py)

## Thursday offers

**`bet365-receiving-yards-2025.csv` · 695 rows**

We matched [player identifiers](https://github.com/gcampb41/nfl_data-/blob/5133c1b7ff56608cd1c2924d60512a6f33eaf99d/data/processed/football/nfl/player_props/2025.parquet) and [events](https://github.com/gcampb41/nfl_data-/blob/5133c1b7ff56608cd1c2924d60512a6f33eaf99d/data/processed/football/nfl/game_lines/2025.parquet) from gcampb41's NFL archive to the [schedule](https://github.com/nflverse/nfldata/blob/1439c6253b0de5f8c378e21a382dbf606c6166d1/data/games.csv). For Weeks 4–18, we used Thursday morning snapshots before kickoff. We interpreted the archive's unlabeled update clock as UTC and kept quotes less than 15 minutes old.

Each offer needed one unambiguous bet365 line and both American prices at the same update. Preserve the book and event IDs, snapshot, update and kickoff timestamps, `line_yards`, `over_american` and `under_american`. All lines fell on half yards.

The recorded updates preceded publication by 22 to 111 seconds, rounded to whole seconds. This check cannot verify when a customer could have acted on the quote.

Only after recording decisions did we use `participation_status` and `receiving_yards`. The 680 appearances and 15 absences support hypothetical returns. The 680 priced appearances span 117 receivers in 207 games. Players recur across weeks. Actual sportsbook settlement remains unverified.

<details>
<summary>Archived snapshots by week and prepared file checksums</summary>

[4](https://github.com/gcampb41/nfl_data-/blob/35b1c9910ef8693cfc6d5ac28c8781314beac8e4/data/raw/football/nfl/player_props/2025/4/player_props.parquet) · [5](https://github.com/gcampb41/nfl_data-/blob/64cd4ee74df7e41d6d55a697c84c177864d8a24e/data/raw/football/nfl/player_props/2025/5/player_props.parquet) · [6](https://github.com/gcampb41/nfl_data-/blob/6b28bab65b23688d09fa3921c71c130b15060ae7/data/raw/football/nfl/player_props/2025/6/player_props.parquet) · [7](https://github.com/gcampb41/nfl_data-/blob/cc79047c7033db12480f430ee4f2b832c11de337/data/raw/football/nfl/player_props/2025/7/player_props.parquet) · [8](https://github.com/gcampb41/nfl_data-/blob/19a3782a29344e8c74210c0c2443d88602ea58ea/data/raw/football/nfl/player_props/2025/8/player_props.parquet) · [9](https://github.com/gcampb41/nfl_data-/blob/dbcb3bfd42f196e2fca0ba75662a61485fd41b20/data/raw/football/nfl/player_props/2025/9/player_props.parquet) · [10](https://github.com/gcampb41/nfl_data-/blob/132ef156d7885874704bf0dd6f88971b1b041d18/data/raw/football/nfl/player_props/2025/10/player_props.parquet) · [11](https://github.com/gcampb41/nfl_data-/blob/771e8290751881c0bd67f07ff2cacdb2c281b667/data/raw/football/nfl/player_props/2025/11/player_props.parquet) · [12](https://github.com/gcampb41/nfl_data-/blob/59cbc85d537211fe4038ae559c79d7817c172747/data/raw/football/nfl/player_props/2025/12/player_props.parquet) · [13](https://github.com/gcampb41/nfl_data-/blob/7afe32185da3211e9e1b1766e286a28d2d0818e2/data/raw/football/nfl/player_props/2025/13/player_props.parquet) · [14](https://github.com/gcampb41/nfl_data-/blob/7eb2b293da8d1b8030db9d7406c284f0367f2a42/data/raw/football/nfl/player_props/2025/14/player_props.parquet) · [15](https://github.com/gcampb41/nfl_data-/blob/ab73fb2d246614d3bcdde25619d81592b97c2ba5/data/raw/football/nfl/player_props/2025/15/player_props.parquet) · [16](https://github.com/gcampb41/nfl_data-/blob/00d238dcb385307e602afc82a052aab26e5fb827/data/raw/football/nfl/player_props/2025/16/player_props.parquet) · [17](https://github.com/gcampb41/nfl_data-/blob/3017ce7741b409fee0871775c7904a842a57020c/data/raw/football/nfl/player_props/2025/17/player_props.parquet) · [18](https://github.com/gcampb41/nfl_data-/blob/1b3203c8009c96acdd12ee67fb0d3b1133b5ab94/data/raw/football/nfl/player_props/2025/18/player_props.parquet)

SHA-256 for the Wednesday file

```text
d7f27355a717ea5704a18d749d2fd8cf5a769e1c407b5f4aba22aedb043bd102
```

SHA-256 for the Thursday file

```text
1229abf3edb4b60c5733bb554d973c80c7e7e6d68607e962a650694292a330f4
```

</details>
