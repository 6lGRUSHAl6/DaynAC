# DaynAC

[![Build](https://github.com/6lGRUSHAl6/DaynAC/actions/workflows/release.yml/badge.svg)](https://github.com/6lGRUSHAl6/DaynAC/actions/workflows/release.yml)
[![Version](https://img.shields.io/github/v/release/6lGRUSHAl6/DaynAC)](https://github.com/6lGRUSHAl6/DaynAC/releases)
[![License](https://img.shields.io/github/license/6lGRUSHAl6/DaynAC)](LICENSE)
![Platform](https://img.shields.io/badge/Paper-1.21.11%2B-blue)
![Language](https://img.shields.io/badge/Kotlin-JVM-7F52FF?logo=kotlin&logoColor=white)

* [Русский](README.md)

> [!CAUTION]
> **Early alpha.** Behavior, settings and file formats may change from release to release - check the release notes and run `/daynac eval` before touching thresholds.

**A neural-network anti-cheat for Minecraft PvP servers.** Detects external aim assistance (AimBot / KillAura) through behavioral hit patterns - no speed-hack checks, packet sniffers, or other conventional techniques. The model is trained on datasets that you collect yourself on your server.

The target use case is **1.9+ no-cooldown PvP**, where legitimately high CPS is not evidence of cheating: the distinction between legitimate play and cheating is based not on click speed, but on aiming geometry and timing.

## Contents

- [Highlights](#highlights)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Commands](#commands)
- [Permissions](#permissions)
- [Collecting a dataset](#collecting-a-dataset)
- [Training and evaluating the model](#training-and-evaluating-the-model)
- [How decisions are made](#how-decisions-are-made)
- [Player monitoring (GUI)](#player-monitoring-gui)
- [Configuration](#configuration)
- [Plugin files](#plugin-files)
- [Architecture](#architecture)
- [Known limitations](#known-limitations)
- [Development](#development)
- [License](#license)

---

## Highlights

- **A model tailored to your server.** No shipped signatures: the network learns from data you recorded yourself - both the legit and the cheat sessions are played by your people.
- **Behavior, not clicks.** 343 features per window of 16 hits: aiming geometry, rotation entropy, timing predictability. Details in [How it works](#how-it-works).
- **Zero ML dependencies.** A compact pure-Kotlin MLP (343→64→32→16 by default; hidden layer sizes are configurable via `hidden-layers` in config.yml): neither Python nor PyTorch is needed on the server.
- **The main tick stays free.** Inference runs in separate daemon threads; model weights are an immutable snapshot behind an `AtomicReference`, so retraining on a live server never blocks detection.
- **Configuration without a restart.** `/daynac reload` applies thresholds, punishment settings and even the network architecture on the fly; an invalid config applies nothing - the previous values keep working.
- **Everything stays local.** The dataset, model and config live in `plugins/DaynAC/`; there is no telemetry; player UUIDs never end up in CSV files - SHA-256 pseudonyms with a salt are used instead.
- **Honest metrics.** Wilson confidence intervals in `/daynac eval`, session-based splitting against data leakage, and explicit warnings while there is not enough data yet.
- **Cautious punishment.** Kick/ban only after several independent windows in a row, smooth damage reduction before that, and an inactivity reset that still remembers a suspicious score.
- **Admin-friendly.** Alerts with a cooldown and aggregation, a customizable kick/ban screen, a monitoring GUI with teleport, and temporary exemptions for streamers and testers.

### Comparison of approaches

| | **DaynAC** | Classic CPS checks | Packet anticheats |
|---|---|---|---|
| What it analyzes | the geometry and timing of every hit | click frequency per window | packet anomalies against client signatures |
| Required input | your dataset (hundreds of vectors per class) | nothing | an up-to-date protocol parser for every client release |
| Blind spot | deaf until the dataset exists | in 1.9+ PvP legitimate players click just as fast | every new client version is a new arms race |

---

## How it works

```mermaid
flowchart TB
    hit["Player hit<br/>ENTITY_ATTACK, both are players"] --> track["SnapshotTracker<br/>per-tick rotation and velocity snapshots"]
    track --> hitdata["HitData<br/>21 features per hit"]
    hitdata --> feat["FeatureExtractor<br/>window of 16 hits<br/>16 × 21 + 7 aggregates = 343 features"]
    feat --> nn["NeuralNetwork<br/>343 → 64 → 32 → 16 → 1<br/>pure Kotlin"]
    nn --> score["Cheat probability 0…1<br/>on every hit"]
    score --> rule{"Thresholds"}
    rule -->|"score ≥ 0.65"| alert["Admin alert<br/>(with cooldown)"]
    rule -->|"average ≥ 0.70"| reduce["Damage reduction<br/>multiplier ≈ 0.83 → 0.67"]
    rule -->|"average ≥ 0.90"| cancel["Damage cancel"]
    rule -->|"≥ 0.95 in 2 independent windows"| punish["Kick / ban"]
```

**Features for each hit:** aim angle, distance, interval between hits and its variation, rotation entropy (abs/signed, yaw/pitch), jitter, XZ velocity, rotation smoothness, snap factor (sudden final adjustment of the aim), micro-corrections, jerk, rotation linearity, reach.

**Window aggregates:** mean angle, coefficients of variation, angle-distribution entropy, lag-1 autocorrelations (mechanical predictability of timing and aim), R² of the angle's linear trend (monotonic final adjustment of the aim).

CPS is deliberately not used as a feature: in no-cooldown PvP, legitimate players click fast and steadily. Mechanical regularity is captured by the autocorrelation of hit intervals, not by their absolute speed.

If the pause between hits exceeds 2 seconds, the interval history is reset: it counts as a new fight, and the old timing statistics are no longer relevant.

> [!NOTE]
> Only **landed** `ENTITY_ATTACK` hits between players are recorded. Hits cancelled by other plugins and sword sweep attacks never enter the history.

The hidden layer sizes are set in config.yml (`hidden-layers`, `[64, 32, 16]` by default); the input and output are fixed (343 features and 1 probability).

---

## Installation

### Requirements

| Requirement | Value |
|---|---|
| Server | **Paper 1.21.11 or newer** (the same jar; tested on 1.21.11 and up to 26.3) |
| Java | **21+** for 1.21.11 and **25+** for Paper 26.1+ (a server requirement; the plugin is built for Java 21 and runs on both) |

The plugin is built against the 1.21.11 API, but auxiliary calls (action bar, kick/ban) have fallback paths in case the API turns out to be incompatible on newer Paper versions, so the hit handler does not crash because of it.

### Prebuilt JAR

1. Download `DaynAC-<version>-all.jar` from [Releases](https://github.com/6lGRUSHAl6/DaynAC/releases) (every push to `main` publishes a new build), or build it yourself (see below).
2. Copy the jar into the server's `plugins/` folder.
3. Start the server. The plugin creates `plugins/DaynAC/` with `config.yml`.
4. Adjust the thresholds for your server and apply them with `/daynac reload`.
5. Grant permissions to your staff (see [Permissions](#permissions)): ops only need `daynac.admin`, everyone else gets what they need from the list.

> [!IMPORTANT]
> **Detection stays disabled until a model has been trained.** Until you collect a dataset and run `/daynac train`, the plugin works only as a data collector.

### Building from source

You need Gradle **9.7** (the version from `gradle/wrapper/gradle-wrapper.properties`; there are no wrapper scripts in the repository - CI installs Gradle itself):

```bash
gradle build               # resulting JAR: build/libs/DaynAC-<version>-all.jar
```

To launch a local test server directly from the project:

```bash
gradle runServer                       # Paper 1.21.11 with the plugin (2 GB RAM)
gradle runServer -PmcVersion=26.1.2    # same, on another Minecraft version
```

---

## Quick start

1. Record **several legit sessions** and **several cheat sessions** (see [Collecting a dataset](#collecting-a-dataset)).
2. Run `/daynac train`.
3. Run `/daynac eval` and look at the false-positive rate on your data.
4. Start with alerts only: `punish-enabled: false` or `punish-action: none` (kick/ban disabled), and watch `/daynac allinfo`. Note that damage reduction stays active (see [Known limitations](#known-limitations)).
5. Enable kick first, and ban only once you trust the model.

---

## Commands

Each command requires its own permission (see [Permissions](#permissions)); `daynac.admin` (ops by default) has all of them. Tab completion only offers the subcommands and player names available to the sender.

| Command | What it does | Permission |
|---|---|---|
| `/daynac record <player> <legit\|cheat\|off>` | Record dataset samples for a player | `daynac.record` |
| `/daynac train` | Train the model on the collected dataset | `daynac.train` |
| `/daynac eval` | Test-set metrics across a range of thresholds | `daynac.train` |
| `/daynac dataset export [name] [--no-salt]` | Create a verified `.dac` dataset archive (includes the salt by default) | `daynac.dataset` |
| `/daynac dataset verify <name>` | Fully verify an archive without touching the CSVs | `daynac.dataset` |
| `/daynac dataset import <name> [--replace-salt]` | Restore the CSVs byte-for-byte from a verified archive | `daynac.dataset` |
| `/daynac info` | Dataset, sessions, training metrics, model state and architecture, thresholds, punishment mode, number of exemptions | `daynac.view` |
| `/daynac ver [player]` | Without a name: plugin status; with a name: the player's last and average score and hit count in the current window | `daynac.view` |
| `/daynac allinfo` | Player-monitoring GUI (teleporting from it needs `daynac.spectate`) | `daynac.view` |
| `/daynac reset` | Return from observation to where it started (location and game mode) | `daynac.spectate` |
| `/daynac debug` | Toggle per-hit logging to players with `daynac.alerts` and to the console; the value is saved to `config.yml` | `daynac.config` |
| `/daynac clearflags <player>` | Manually reset a player's flags and current window (also works for offline players) | `daynac.config` |
| `/daynac exempt <player> [time\|off]` | Grant a temporary exemption from detection (`30s`, `5m`, `2h`, `1d`); without time - permanent; `off` - remove | `daynac.exempt.manage` |
| `/daynac reload` | Reload `config.yml` on the fly: thresholds, punishment settings, `hidden-layers` and training hyperparameters are applied immediately; on an error (broken YAML, invalid values) the previous settings stay in force. While `/daynac train` is running, an architecture change is postponed until it finishes | `daynac.config` |

`/daynac dataset ...` commands run on a separate thread and reply when done; `export` and `import` are refused during `/daynac train` or another archive operation, while `verify` is read-only. The transfer workflow, flags and headless usage are described in [Dataset archive `.dac`](#dataset-archive-dac).

---

## Permissions

Permissions are checked per subcommand, so access can be granted in parts (for example via LuckPerms). `daynac.admin` (ops by default) includes all permissions below **except** `daynac.exempt`. The list must match `plugin.yml`.

| Permission | Grants |
|---|---|
| `daynac.view` | `/daynac ver`, `info`, `allinfo` (read-only) |
| `daynac.alerts` | suspicious-hit alerts, punishment notices and the per-hit log (`/daynac debug`) in chat |
| `daynac.spectate` | teleport to a player from `/daynac allinfo` in spectator mode and return via `/daynac reset` |
| `daynac.record` | `/daynac record` |
| `daynac.train` | `/daynac train`, `eval` |
| `daynac.dataset` | `/daynac dataset export`, `verify`, `import` (dataset archiving) |
| `daynac.config` | `/daynac reload`, `debug`, `clearflags` |
| `daynac.exempt.manage` | `/daynac exempt` (grant and revoke temporary exemptions) |
| `daynac.exempt` | permanent exemption from detection; **not** part of `daynac.admin` |

LuckPerms example:

```
/lp group moderator permission set daynac.view true
/lp group moderator permission set daynac.alerts true
/lp group senior-mod permission set daynac.spectate true
/lp group dataset-team permission set daynac.record true
```

<details>
<summary><b>Things to know about permissions</b></summary>

- An empty or unknown subcommand requires `daynac.view`, so outsiders cannot list the commands.
- **Grant `daynac.record` only to the people who collect the dataset.** The `legit`/`cheat` label is set by hand by whoever records: a mistaken or deliberately wrong label will poison the model on the next `/daynac train`. While a player is being recorded, detection does not check them.
- `daynac.exempt` is deliberately separate from `daynac.admin`: otherwise a stolen admin account would be immune to the anti-cheat, and admins could not test the plugin on themselves. Grant it explicitly, and only to people you trust.
- `daynac.exempt.manage` is part of `daynac.admin`: an operator can grant temporary exemptions to other players. By itself it does not provide immunity - the exemption must be activated via `/daynac exempt`.
- Temporary exemptions are stored in `exemptions.yml` and expire automatically; permanent immunity (`daynac.exempt`) does not expire.
- A player with any kind of exemption (permission, temporary exemption, active recording) is neither analyzed nor subject to damage reduction.
- `daynac.spectate` is re-checked on every click in the GUI, and `daynac.view` while it is open: a revoked permission takes effect immediately.

</details>

---

## Collecting a dataset

1. Ask a trusted player (or connect a second account) to take part in a PvP duel.
2. Enable recording:

   ```
   /daynac record <player> legit    # player plays legitimately
   /daynac record <player> cheat    # player uses cheats
   /daynac record <player> off      # stop recording
   ```

3. A feature vector is recorded every 16 hits (non-overlapping windows) in `plugins/DaynAC/legit_vectors.csv` and `cheat_vectors.csv`. The hit counter is local to the session: the first window fills in exactly 16 recorded hits. Players in recording mode are not checked by detection: they are exempt while data is being collected (permanent exemption is granted by `daynac.exempt`).

While recording, the player sees in the action bar how many vectors have been written and how many hits remain until the next one; on `off`, the command reports how many vectors the session produced.

Two metadata columns are appended to each vector:

- `session_id`: one recording, from `record <player> legit|cheat` until `off` (format `20261010-174225-3fa9`);
- `player_hash`: a pseudonym for the player, the SHA-256 of the UUID with the salt from `dataset.salt`. The UUID itself is never written to the CSV.

These columns are not used for training; they are used to split the dataset. Files in the old format are upgraded automatically, with a `*.bak` backup created first; old rows remain ungrouped. Do not lose or publish `dataset.salt`: without it, hashes for new recordings will not match the old ones. Malformed CSV rows are skipped during training with a warning in the console.

> [!TIP]
> **Data quality is what it all comes down to:**
>
> - you need **both classes** in comparable numbers (hundreds of vectors per class);
> - variety matters more than quantity: different distances, movement, targets, cheat settings;
> - record **at least 3 separate sessions per class**, preferably with different players; otherwise a proper group-based split is impossible;
> - include "hard" legit players (high DPI, low sensitivity, fast aim): they are where the model most often makes mistakes.

**Feature versioning.** If you change what any feature means, bump `FeatureExtractor.FEATURE_VERSION` (currently **2**: the signed entropy uses 11 bins, ±20° for yaw and ±10° for pitch). On startup the plugin compares it with `dataset.featver`: incompatible datasets are renamed to `<name>.featv<N>.bak` (nothing is deleted), and an incompatible model is renamed to `model.dat.old`.

---

## Training and evaluating the model

### `/daynac train`

- Splits the dataset 60/20/20 into train/validation/test (stratified by class) and normalizes features (z-score) using the training portion only.
- If there are ≥ 3 groups per class, it splits by **whole groups** (`training.split-by: session` or `player`), so windows from the same player never end up in both training and testing. With fewer groups, the split is random by window, and the plugin warns that the metrics are likely inflated.
- Trains with early stopping on validation loss and restores the best weights. The test set is not used for training or epoch selection.
- Parameters: Adam, one sample at a time, BCE, up to 1000 epochs; validation loss is checked every 5 epochs. `learning-rate` (0.001), `l2-lambda` (0.0001), `dropout-rate` (0.15) and `patience` (15 checks) are set in `config.yml` (section `training`) and validated by `/daynac reload`.
- At least 10 vectors in total and at least 5 per class are required (in practice, hundreds are recommended).
- Training runs in a background thread, and only one run can be active at a time. Progress is shown in real time: a live progress bar in the action bar (for the player, at most twice a second) and progress updates in chat every 10% of the epochs.
- On completion: a report with train/validation/test metrics, a description of the split, and the train/validation gap (overfitting, warning threshold 5 percentage points); the model is saved to `model.dat` together with the test set and the split (so the `/daynac eval` report survives a restart), and detection is enabled automatically.

A large gap between train and validation accuracy means the data is insufficient or too uniform.

> [!NOTE]
> An optional `-Ddaynac.training.fast-math=true` JVM flag enables a faster Adam step (bias-correction divisions are hoisted out of the per-weight loop). On the sample dataset it trained ~15% faster with identical accuracy/FPR and a loss difference below 1e-5. It is disabled by default: enable it only after comparing the metrics on your own dataset.
>
> The same run can be measured without a server: `./gradlew benchTrain --args="run/plugins/DaynAC 1000 -1"`, or with the fast path via `./gradlew benchTrain -PfastMath --args="run/plugins/DaynAC 1000 -1"`. The benchmark reads the same `config.yml`/CSV files and prints timings, metrics and the SHA-256 of `model.dat`. The `run/plugins/DaynAC` directory is created by the server and is not tracked in git, so it must exist locally before measuring.

### `/daynac eval`

Shows precision, recall, F1 and FPR on the test set for a range of thresholds (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99), with 95% Wilson confidence intervals; the current `reduce-threshold` is marked in the table. A threshold is recommended only if the **upper bound** of the FPR is ≤ 1%. Even with zero errors, this requires ≥ 381 legit windows in the test set (roughly 1,900 legit vectors in the whole dataset). Until you have that much data, the plugin will tell you plainly that a low FPR is not statistically confirmed.

> [!IMPORTANT]
> The threshold report survives a server restart: the test set and the split are saved into `model.dat` at training time, so `/daynac eval` and the test metrics in `/daynac info` keep working after a restart, without retraining. For a `model.dat` created by an older plugin version (without a test set), run `/daynac train` once.

---

## How decisions are made

A cheat probability is computed on **every** hit from the last 16 hits, so neighboring scores are almost identical (windows overlap by 15 of 16 hits).

| What | Rule |
|---|---|
| Alert (players with `daynac.alerts`) | the current hit's score ≥ `flag-threshold` (0.65), at most once per `alert-cooldown-seconds` (5 s) per player |
| Damage reduction | the average of the last `max-recent-predictions` (10) predictions ≥ `reduce-threshold` (0.70): the multiplier falls smoothly from ≈0.83 to ≈0.67 |
| Damage cancel | the same average ≥ `cancel-threshold` (0.90) |
| Kick / ban | score ≥ `punish-threshold` (0.95) in `punish-confirm-windows` (2) **independent** windows in a row |

False-positive safeguards:

- the damage multiplier is calculated from **previous** predictions, so a player with no history always deals full damage on the first hit;
- a window counts as independent only if it arrives at least 16 hits after the previously counted one (no hits in common). By default, punishment therefore needs roughly 32 consecutive hits at ≥ 0.95. An independent window gets up to 8 extra hits (half a window) to reach the threshold; if it is still below, the streak is broken;
- after a punishment the streak is consumed: a repeat requires a fresh full streak (this also applies to modes without kick/ban);
- inference runs asynchronously, so the server's main tick is never blocked.

### Alerts and cooldown

Verdicts arrive on every hit, so without limits a suspicious player would flood the admins' chat. The first suspicious hit alerts immediately, and hits inside the cooldown are not lost: their count and maximum score arrive as an aggregate in the next message. The cooldown affects messages only - damage reduction and punishment work unchanged.

The following bypass the cooldown:

- the alert that counts the last window of a streak right before a real kick/ban (only if `punish-enabled: true` and `punish-action` is not `none`; in observation modes the cooldown applies to every message);
- the notice about the punishment itself - everyone with `daynac.alerts` receives it, even if regular alerts had been suppressed;
- the final aggregate when a fight ends (inactivity reset or `/daynac clearflags`): the accumulated suppressed hits go out in one message, after which the cooldown is lifted and the first suspicious hit of the next fight alerts immediately.

`alert-cooldown-seconds: 0` restores an alert on every hit. Alerts are mirrored to the console without color codes.

### Inactivity reset

If a player has not hit anyone for longer than `inactivity-reset-seconds`, their flags are cleared: active predictions and the hit window are discarded, and the next 16 hits fill a new window. The check runs once a second and additionally on every hit. So that a cheater does not get a clean slate after 30 seconds of silence, the plugin remembers their average score (if it was ≥ `reduce-threshold`) for another `carry-over-seconds`: the score decays linearly to zero, and until a new window is filled, damage is calculated from it.

The log is not cleared by the reset: the player stays in `/daynac allinfo` with "Recent hits" and their maximum, and the card shows progress of the new window (`Hits: n/16`) and the verdict "Flags cleared after inactivity". The reset affects only online players. The data of players who have left is kept until TTL cleanup (1 hour, checked every 15 minutes), giving admins time to review it.

### Manual reset

The command `/daynac clearflags <player>` clears flags and resets the window immediately, without waiting for inactivity. Unlike the inactivity reset, the manual reset **does not** preserve the carry-over score: damage goes back to full from the first hit. The log and hit counter are also not cleared.

### Punishment

When a streak is confirmed, `punish-action` is executed:

| Value | What happens |
|---|---|
| `none` | nothing but a console log entry (the streak is still consumed) |
| `kick` | kick with the screen from `punish-message.kick` |
| `ban` | profile ban with the message from `punish-message.ban`; with `ban-with-ip: true`, a profile and IP ban with the message from `punish-message.ban-ip` |

If the kick/ban API is unavailable on your server version, the plugin runs the console command instead (`kick`, `ban` or `ban-ip` with `punish-reason`). After a punishment the player is removed from the tracking maps and from the GUI. The text on the punished player's screen is customized with templates, see [Configuration](#configuration).

### Example chat alert

```
[DaynAC] Steve: unusual hit 0.971 > threshold 0.65 - recent hits: 0.93 0.95 0.97 0.97 (average: 0.953) [punishment windows: 1/2, next window in 9 hits] [6 more hits in 5 s, max 0.98]
```

The `[punishment windows ...]` block appears once a confirmation streak is open, and `[N more hits ...]` when hits suppressed by the cooldown are included in the message. The notice about a punishment looks like this:

```
[DaynAC] Steve: auto-kick - average score 97.3%
```

---

## Player monitoring (GUI)

`/daynac allinfo` opens a menu with all tracked players (including those who have already left, until TTL cleanup):

- **Sorting:** online players first, then by descending maximum score over the last window of 16 hits (old spikes do not lift a player in the list), then by name. The order is stable between openings.
- **Dashboard:** the top row shows the total number of tracked players and how many are online.
- **Pages:** 36 players per page below the dashboard, with navigation buttons at the bottom; the page is remembered, so reopening the menu brings you back to the same one.
- **Player card:** online status, window progress (`Hits: n/16`), recent scores, maximum, average, ping, and a verdict (`Most likely legit` → `Needs observation` → `Suspicious` → `Dangerous cheater`; after an inactivity reset - `Flags cleared after inactivity`). If there are no predictions, the card explains why: the window is not yet filled, the player is in recording mode, or detection is disabled.
- **Observation:** left-clicking a card (permission `daynac.spectate`) switches the admin to spectator mode and teleports them to the player. The return point is remembered on the first click, and you can switch between players; `/daynac reset` takes you back to the original place and game mode. Changing your game mode manually ends the observation and drops the return point.

Menu items cannot be taken out of the inventory.

---

## Configuration

`plugins/DaynAC/config.yml`:

```yaml
hit-logging: false           # log every hit (toggled by /daynac debug)

# Hidden layer sizes of the network. A single number means one layer (hidden-layers: 32).
# Limits: 1..8 layers, each sized 1..512. Changing the architecture makes the current
# model.dat incompatible: after /daynac reload detection stays disabled until
# /daynac train (model.dat is kept - restore the previous value and the model
# works again without retraining).
hidden-layers: [64, 32, 16]

detection:
  flag-threshold: 0.65       # threshold for admin alerts
  reduce-threshold: 0.70     # start reducing damage
  cancel-threshold: 0.90     # cancel damage completely
  punish-threshold: 0.95     # automatic kick/ban threshold
  punish-confirm-windows: 2  # consecutive independent windows (16 hits each) that must be >= punish-threshold
  punish-enabled: true       # false = no kick/ban (alerts and damage reduction keep working)
  punish-action: kick        # none | kick | ban
  ban-with-ip: false         # ban: also ban by IP (NAT networks may affect innocent players)
  punish-reason: "KillAura (detected by DaynAC neural network)"
  max-recent-predictions: 10 # averaging window for damage and punishment
  alert-cooldown-seconds: 5  # at most one alert per player per this period (0 = every hit)
  inactivity-reset-seconds: 30  # after this long without hits, flags are cleared (0 = disabled)
  carry-over-seconds: 600    # how long to remember the score after an inactivity reset (0 = don't)

  # Text on the punished player's screen. A string or a list of strings (each is a new line).
  # Colors: &-codes and hex &#RRGGBB. The ban-ip key is optional: if unset, ban is used.
  punish-message:
    kick:
      - "&c[DaynAC] &f{reason}"
      - "&7Average probability: &f{score}"
      - "&7If this is a mistake, contact the staff."
    ban:
      - "&cYou have been banned from this server."
      - "&7If this is a mistake, contact the staff."

training:
  split-by: session          # session | player: what to split train/val/test by
  learning-rate: 0.001       # Adam step (usually 0.001–0.003)
  patience: 15               # validation checks without improvement; 0 = no early stopping
  l2-lambda: 0.0001          # L2 penalty on weights (1e-4); 0 = disabled
  dropout-rate: 0.15         # hidden-layer dropout; 0 = disabled, < 1
```

Placeholders in `punish-message`:

| Placeholder | Value |
|---|---|
| `{reason}` | `punish-reason` |
| `{player}` | the punished player's name |
| `{score}` | average probability as a percentage, for example `97.3%` |
| `{average}` | the same as a number, for example `0.973` |
| `{action}` | `kick`, `ban` or `ban-ip` |

> [!IMPORTANT]
> Threshold ordering is validated at startup and at `/daynac reload`: `flag ≤ reduce < cancel ≤ punish`; also `punish-confirm-windows ≥ 1`, `max-recent-predictions ≥ 1`, and `alert-cooldown-seconds`, `inactivity-reset-seconds` and `carry-over-seconds` cannot be negative. The `detection` options, `hidden-layers`, `hit-logging` and the `training` hyperparameters (`learning-rate`, `patience`, `l2-lambda`, `dropout-rate`) are applied by `/daynac reload` without a server restart: thresholds and punishment settings are applied atomically (either fully new or fully previous), and after a `hidden-layers` change detection only works with a model of the new architecture. Training hyperparameters are read on every `/daynac train` and do not affect an already trained model (retrain to apply them). Ranges: `learning-rate` 0.000001..1.0, `patience` ≥ 0, `l2-lambda` ≥ 0, `dropout-rate` 0..0.99. A YAML syntax error or an invalid value applies nothing.

---

## Plugin files

Everything is stored locally in `plugins/DaynAC/`. There is no telemetry.

| File | Purpose |
|---|---|
| `config.yml` | settings |
| `legit_vectors.csv`, `cheat_vectors.csv` | the dataset (vectors + `session_id`, `player_hash`) |
| `dataset.salt` | salt for `player_hash`; do not lose or publish it |
| `dataset.featver` | the feature version the dataset was collected with |
| `*.dac` | compressed dataset archive for transfer/long-term storage (see below) |
| `model.dat` | the trained model (weights, normalization, feature version, train/validation/test metrics, test set and split) |
| `exemptions.yml` | temporary exemptions from detection (UUID + expiration time) |
| `*.bak`, `*.featv<N>.bak`, `model.dat.old` | backups made on a format or feature-version change; `*.preimport-*.bak` — copies made before restoring an archive |

### Dataset archive `.dac`

**Why.** A `.dac` is a snapshot of the dataset for moving it to another server, long-term storage, or a "restore point" before a feature-version change. It is **not a working store**: the plugin keeps appending to plain `legit_vectors.csv` / `cheat_vectors.csv`, and training always reads the CSVs. Unpacking is needed only once — before training on a transferred dataset.

The archive contains only the two CSVs and (by default) `dataset.salt`. `model.dat`, `config.yml` and `exemptions.yml` are **not** included — copy them separately when migrating a server if you need them.

#### Quick workflow

1. On the source server: `/daynac dataset export` (safe on a running server). Without a name it creates `dataset-YYYYMMDD-HHMMSS.dac` in `plugins/DaynAC/`. The command is asynchronous; an existing archive with that name is replaced only after the new one passes its self-check. Note what `verify` reports.
2. Copy the `.dac` to the target server by any means (an archive containing the salt — over a secure channel only).
3. On the target: `/daynac dataset verify <name>` to see the feature version, window, row counts and whether the salt is present. Verify is read-only and never changes the dataset.
4. `/daynac dataset import <name>` to restore the CSVs. A different feature version, window or feature count is refused. A different salt requires an explicit `--replace-salt` (see below).
5. Check `/daynac info` and run `/daynac train` if needed. Import does not start training by itself.

#### Commands and flags

| Command | Flags | Behavior |
|---|---|---|
| `/daynac dataset export [name]` | `--no-salt` — leave the salt out | Takes a consistent CSV snapshot under the dataset lock, writes it to a temporary file, reads it back and verifies it, then publishes the archive. Salt is included by default. |
| `/daynac dataset verify <name>` | none | Full check: signature, format version, CRC of every chunk, archive SHA-256, size and SHA-256 of each restored CSV, training-row counts. Writes nothing. |
| `/daynac dataset import <name>` | `--replace-salt` — allow replacing the local salt | Validates the archive, checks feature version/window/salt, creates backups and atomically replaces the CSVs. Rolls back on any error. |

An archive name must be flat and inside `plugins/DaynAC/` (letters, digits, `.`, `_`, `-`; no paths or `..`). The `.dac` extension may be omitted. Flags can appear anywhere and are never treated as a filename. Tab completion offers the subcommands, `.dac` files in the plugin folder and the flags.

`export` and `import` are refused while `/daynac train` is running or another archive operation is in progress: this protects the dataset from concurrent writers. `verify` can be run at any time.

#### Headless usage

The same three operations are available through Gradle tasks from the project root (same archiver code, same checks):

```text
./gradlew datasetExport  --args="run/plugins/DaynAC run/dataset.dac"
./gradlew datasetExport  --args="run/plugins/DaynAC run/public.dac --no-salt"
./gradlew datasetVerify  --args="run/dataset.dac"
./gradlew datasetImport  --args="run/dataset.dac run/plugins/DaynAC"
./gradlew datasetImport  --args="run/dataset.dac run/plugins/DaynAC --replace-salt"
```

Flags are separated from positional arguments and work in any position. **Unlike the in-game commands, the CLI does not share the server's lock**: run `export`/`import` with the server stopped, otherwise the snapshot may miss vectors still sitting in the write buffer. `verify` only reads the archive and is safe while the server runs.

#### What is guaranteed

- **Byte-for-byte reversible.** Regular rows are stored as raw `Double` bits (no float rounding), column-major, in blocks of 128 rows. Rows that cannot be printed back verbatim (unusual number formatting, empty lines, headers, junk) are stored verbatim in a raw chunk. Restored CSVs match the originals byte for byte, including CRLF and trailing line endings.
- **Manifest.** The header records the format version, feature version, window size, feature count, per-class training-row counts, creation time, salt SHA-256 and the SHA-256 of each source CSV. An archive from another feature version, window or feature schema is refused.
- **Two checks.** CRC32 of every chunk's payload plus SHA-256 over all bytes up to the end marker. A bad chunk, a truncated file or trailing bytes are rejected by `import` and `verify` **before** any file is replaced.
- **Checked before publishing.** `export` writes a temporary file, reads it back with the same decoder, checks it against the manifest and only then atomically publishes it; the temporary file is flushed to disk (`fsync`). Stale leftovers from interrupted operations older than an hour are cleaned up automatically.
- **Atomic install with rollback.** Before replacement, the current CSVs are copied to `*.preimport-*.bak`. Pending vectors are first flushed into the **current** files so they cannot mix with the restored dataset. If anything fails after the first replacement, the previous files are restored from backups; if the rollback itself fails, the backups are deliberately kept. Backups also remain after a successful import — remove them manually once you are satisfied with the dataset.
- **Salt under control.** By default the archive includes `dataset.salt`, so `player_hash` values match hashes of newly recorded players. Comparison trims whitespace. If the server's salt differs, import refuses to replace it without `--replace-salt`.

#### Salt in detail

`dataset.salt` is a secret: `player_hash` values are derived from it. **An archive containing the salt is sensitive** — transfer it only over a secure channel. For public distribution use `--no-salt`: such an archive restores the CSVs but leaves the target server's local salt untouched.

`--replace-salt` is only for a deliberate switch to a different salt (for example, moving to a clean server with its own salt). It changes `player_hash` for **all future** samples, so older rows will carry hashes made with the previous salt. The old salt file is preserved as `*.preimport-*.bak`. If the salts already match, `--replace-salt` replaces nothing.

#### Format (for the curious)

The format is versioned (currently v1) and needs no external libraries: `deflate` comes from `java.util.zip` in the JDK. Roughly:

```text
DAYNAC01 | int version | int flags | int featVer | int window | int featCount
         | int legitRows | int cheatRows | long createdAt | byte[32] saltSha
chunks: [type:1][payloadLen:4][deflateLen:4][crc32:4][deflate(payload)] ...
        1 FILE (length + SHA-256 + plan), 2 PLAN (0=numeric, 1=raw line),
        3 NUMERIC (double bits, column-major), 4 RAW (length-prefixed lines), 5 SALT, 0 END
SHA-256(all bytes through END) | DACEND01
```

Decoder limits protect against a hostile or broken archive: lines up to 16 MB, plan up to 16 MB, chunk payload up to 64 MB. On the sample dataset (1863 rows, ~10.6 MB of CSV) the archive is ~3.6 MB; data is written in chunks, so memory use does not grow with the dataset.

---

## Architecture

<details>
<summary><b>Source layout and key engineering decisions</b></summary>

```text
src/main/kotlin/zov/grusha/daynAC/
├── DaynAC.kt              # entry point: events, commands, dataset recording, training
├── compat/
│   └── Compat.kt          # Paper version compatibility (action bar)
├── permissions/
│   └── Permissions.kt     # plugin permissions and the subcommand → permission table
├── exemptions/
│   └── ExemptionManager.kt# temporary player exemptions from detection
├── tracking/
│   ├── CombatMath.kt      # geometry: aim angle, distance, reach
│   ├── HitData.kt         # feature snapshot for a single hit
│   ├── HitTracker.kt      # sliding window of hit history
│   ├── PlayerSnapshot.kt  # rotation/velocity deltas per tick
│   └── SnapshotTracker.kt # per-tick player snapshots, rolling metrics
├── ml/
│   ├── FeatureExtractor.kt# hit window → 343-feature vector
│   ├── DatasetManager.kt  # CSV datasets, sessions, feature version
│   ├── DatasetArchive.kt  # lossless .dac archive: manifest, CRC/SHA, atomic import
│   ├── NeuralNetwork.kt   # MLP + backprop, lock-free inference
│   └── Stats.kt           # Wilson intervals and sample-size estimate for /daynac eval
├── detection/
│   └── DetectionEngine.kt # asynchronous inference, thresholds, alerts, punishments
└── gui/
    └── AllInfoGUI.kt      # player monitoring GUI
```

Key engineering decisions:

- **Dependency-free neural network.** MLP 343→64→32→16→1 in pure Kotlin (ReLU + sigmoid, BCE, Adam, He initialization, L2, dropout, gradient clipping). Neither PyTorch nor Python is needed. Hidden layer sizes change on the fly via `hidden-layers` + `/daynac reload`: the network is rebuilt atomically under a mutex, and inference buffers are tied to the weight snapshot, not to a global architecture.
- **Lock-free inference.** Weights live in an immutable snapshot behind an `AtomicReference`: `predict()` takes no locks, and retraining on a live server does not block detection. Inference runs in two daemon threads.
- **Atomic model publishing.** `train` and `loadFrom` are serialized with a mutex, and the model file is written via tmp+rename, so a server crash cannot corrupt `model.dat`.
- **Atomic settings swap.** Thresholds live in an immutable snapshot behind a single `@Volatile` reference: `/daynac reload` validates the whole config and swaps the settings in one reference assignment. Every property read returns either the fully old or the fully new snapshot; briefly mixing values from the two sets within a single hit is safe because each set is validated on its own.
- **Data-leakage protection.** Non-overlapping windows when recording, session/player-based splitting, class stratification, and normalization from the training portion only.
- **Feature versioning.** Old datasets and models are never silently mixed with new ones.
- **Custom dataset archiver.** `.dac` stores doubles bit-exactly and restores CSVs verbatim; the manifest, CRC32/SHA-256, export self-check and atomic import with backups prevent a corrupt or incompatible archive from replacing the working dataset.
- **Bounded memory growth.** Per-player state maps are cleaned by TTL (1 hour), the score log is capped at 100 entries, and expired exemptions are removed lazily and on a schedule.
- **Single-threaded data.** `HitTracker` and the detection handlers run only on the Bukkit main thread; only `predict` is computed asynchronously.
- **Version compatibility.** Cosmetic and auxiliary calls (action bar, kick/ban) have a fallback path on `LinkageError`.

</details>

---

## Known limitations

- Only **landed** hits are analyzed. Misses and arm swings are not considered.
- **Ping is not accounted for.** The aim angle is computed against the victim's current server-side position, without latency compensation. Ping is shown in the GUI but is not fed into the model.
- No pretrained model is shipped: the model is only as good as your dataset.
- Output probabilities are not calibrated: 0.70 does not necessarily mean "70% cheater". Rely on `/daynac eval`, not on absolute numbers.
- `punish-enabled: false` and `punish-action: none` disable only kick/ban. Damage reduction and cancellation stay active; there is no separate switch yet. To exclude a player from detection entirely, use exemptions (`/daynac exempt` or the `daynac.exempt` permission).
- Changing `hidden-layers` makes the current `model.dat` incompatible: after `/daynac reload` detection stays disabled until `/daynac train` (unless a model.dat matching the new architecture is already in place).
- Detection state (scores, carry-over, confirmation streaks) is kept in memory and does not survive a restart.

---

## Development

```bash
gradle build         # build the shadowJar
gradle runServer     # local test server
```

The permission list in `Permissions.kt` must match `plugin.yml`: when adding a permission, update both files. If you change what any feature means, bump `FeatureExtractor.FEATURE_VERSION` (see [Collecting a dataset](#collecting-a-dataset)).

Found a bug, a false positive, or have an idea - open an [Issue](https://github.com/6lGRUSHAl6/DaynAC/issues).

Releases are published by GitHub Actions: every push to `main` builds a jar and creates a release versioned `<version from gradle.properties>.<build number>`. To push without a release, start the commit message with `[skip release]`.

---

## License

MIT
