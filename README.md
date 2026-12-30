# ECHO: load forecasts that stay accurate after flexible devices have read them

This is the code for the experiments of the article. It simulates customer groups in which flexible devices read a published load forecast and change their consumption, and it compares ECHO with 22 other forecasting methods. The archive contains code only. The input data, the weights of the pretrained forecasters, and the results are not included.

## 1. Environment

The experiments run on a CPU. They were tested with Python 3.13 on Linux.

    python -m venv venv
    . venv/bin/activate
    pip install -r requirements.txt

The weights of `amazon/chronos-2` and `amazon/chronos-bolt-small` are downloaded from Hugging Face when a run needs them for the first time (about 0.6 GB together). Afterwards, `HF_HUB_OFFLINE=1` avoids further requests.

## 2. Input data

Place the public files in `data/raw` under the names in the first column, and then run `python prepare_data.py`. The environment variable `ECHO_DATA` can name another folder instead of `data`.

| File in `data/raw` | Source | File at the source | Columns that are read |
|---|---|---|---|
| `eld.zip` | UCI Machine Learning Repository, ElectricityLoadDiagrams20112014, https://doi.org/10.24432/C58C86 | the complete archive with `LD2011_2014.txt` | time, one column per customer |
| `lcl/*.csv` | Low Carbon London, https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households (also UK Data Service, SN 7857, https://doi.org/10.5255/UKDA-SN-7857-2) | the 168 half-hourly files `LCL-June2015v2_*.csv` | the first four: household, tariff group (`Std` or `ToU`), time, kWh |
| `Tariffs.xlsx` | same page | price bands of the dynamic tariff in 2013 | time, band (`Low`, `Normal`, `High`) |
| `ckw_0.parquet` | https://huggingface.co/datasets/eeJunCao/CKW_smart_meter_dataset, a copy of the open smart meter data of CKW, https://www.ckw.ch/landingpages/open-data | the first parquet file, with 1,260 of 3,778 series | `start`, `target` |
| `aus_0.parquet` | https://huggingface.co/datasets/eeJunCao/Australia_smart_meter_dataset | the first parquet file, with 4,575 of 13,724 series | `start`, `target` |
| `ev1.csv` | https://zenodo.org/records/12730566 | `Dataset1_charging_reports.csv` | `user_id`, `session_id`, `plugin_time`, `plugout_time`, `energy_session` |
| `ev3.csv` | same record | `Dataset3_session_predictions.csv` | `session_id`, `charging_time` |
| `iflex_hourly.csv` | https://zenodo.org/records/8248802 | `data_hourly.csv` | `ID`, `Date`, `Hour`, `Participation_Phase`, `Demand_kWh`, `Temperature24` |
| `iflex_days.csv` | same record | `experiment_days.csv` | `Participation_Phase`, `Price_signal`, `Date`, `Group` |
| `iflex_price.csv` | same record | `price_signals.csv` | `Price_signal`, `Hour`, `Experiment_price_NOK_kWh` |
| `iflex_part.csv` | same record | `participants.csv` | `ID`, `Region`, `Group_Phase2`, `Participation_status_Phase2` |

`prepare_data.py` writes these files to `data`:

| File | Content |
|---|---|
| `base_partial.npz` | groups PT-1, PT-2, PT-3, and AU: load `[600, 24]` under the name of the group, first day `*_start`, number of customers `*_n` |
| `base_ch.npz`, `base_uk.npz` | groups CH and UK: load `b` `[600, 24]`, number of customers `n`, day of the week `dow`, day of the year `doy` |
| `uk_trial.npz` | London trial in 2013: mean load of the homes with the dynamic tariff `yt` and with the standard tariff `ys`, `price`, each `[365, 24]` |
| `iflex_group.parquet`, `iflex_effect.parquet` | Norwegian trial: hourly means per group of homes, change of the load on each signal day |

A row of a load array is a forecast day from noon to noon. Single parts can be prepared by name, for example `python prepare_data.py portugal_australia switzerland`. The experiments need all three `base_*.npz` files. The household trials need only the files in the last two rows, `iflex_days.csv`, and `iflex_price.csv`. The simulations read `ev1.csv` and `ev3.csv` directly from `data/raw`.

## 3. Running the experiments

First test, a single case that takes less than one minute:

    python run.py quick quick 'ECHO,Linear plug-in,LightGBM'

All experiments, tables, and figures:

    sh run_all.sh

`run_all.sh` lists all commands in the order in which they depend on each other, together with the figures and tables that use them. Each line can also be started on its own. Finished runs are skipped, so that an interrupted script can be started again. One run contains 180 days of operation for up to 24 cases, which are simulated side by side. All runs together take about 16 hours on one processor core, and the commands within one block can be started in parallel. The variable `NT` sets the number of threads of PyTorch and is 1 by default.

If only a part of the experiments has been run, `python tables.py NAME` writes a single table. The names are `main`, `region`, `parts`, `conditions`, `homes`, `value`, `period`, `flattening`, `more`, `classes`, `margin`, and `text`. A table whose runs are missing is reported and skipped.

## 4. Experimental conditions

These conditions are fixed in the code, and the commands in `run_all.sh` use them without further options.

| Condition | Setting | Place |
|---|---|---|
| Split in time | days 0 to 419 are the historical data, days 420 to 599 the operation | `T0`, `T1` in `worlds.py` |
| Historical forecasts | on each day one of four simple rules at random, with a smooth variation of 4% | `Worlds.history` in `worlds.py` |
| Publication | at noon, when the forecast day begins, or 12 hours earlier (`hidden 12`, `ahead`) | `loop` in `methods.py`, `Hidden` in `extra2.py`, `extra11.py` |
| Updates | every 30 days, only with days before the update; the pretrained models are not trained | `REFIT` and `loop` in `methods.py` |
| Main comparison | 72 cases: six customer groups, responsive shares of 10, 20, 30, and 40%, device populations 0, 1, and 2 | `main0`, `main1`, `main2` in `run.py` |
| Further cases | 24 cases with physically modeled devices, 24 cases with earlier publication | `phys*` in `extra8.py` and `extra9.py`, `x_hidden` |
| Selection of settings | groups PT-1, PT-2, and PT-3 with device population 100, which the evaluation does not use | `dev` in `run.py` |
| Changed conditions | responsive share of 30% and device population 0 unless Section S-VIII of the supplement states otherwise | `robust.py`, `extra*.py` |
| Household trials | London: six consecutive parts of the event days, each predicted from the other five; Norway: all days with one signal, or with one signal shape, are left out | `main` in `realresponse.py` |
| Random numbers | fixed seeds; the random quantities of a day are identical for all methods | `Fleet.draw` in `worlds.py`, `seed` in `methods.py` |

The results are aggregated in `collect.py` and `tables.py`:

- The error of a day is the mean absolute difference between forecast and load in percent of the mean load of the day. The error of a case is its mean over the 180 days of operation, and the tables give means over cases.
- The 95% intervals come from 10,000 resamples of the six customer groups with replacement.
- The best alternative is the alternative with the smallest error of each case, selected after the evaluation.
- The reserve is the 99% quantile of the load minus the forecast over all hours of the cases with the same responsive share, in percent of the mean load of the day.
- The flattening is the decrease of the variance within the day relative to devices in their habitual hours, in percent of the decrease that the coordinator reaches, on each sixth day of operation.

## 5. Results

| Place | Content | Written by |
|---|---|---|
| `out/TAG/METHOD.npz` | published forecasts `F`, resulting loads `Y`, trust of the devices, and list of cases | `run.py`, `robust.py`, `extra*.py` |
| `out/theory/`, `out/*.json`, `out/*.npz` | theory, coordination, households, learned response | `theory.py`, `realresponse.py`, `outcomes.py`, `extra*.py` |
| `tables/*.tex`, `tables/text_values.txt` | rows of all result tables and values that the text gives | `tables.py` |
| `figures/figure_data.npz`, `figures/fig*.pdf` | data and files of the eight figures | `figure_data.py`, `figures.py` |

`verify.py` repeats parts of the calculation in plain loops, for example the load of the devices and the forecast errors. It also checks that a forecast does not use later data and that the solver reaches a self-consistent forecast.

## 6. Files

| File | Content |
|---|---|
| `worlds.py` | simulated devices and the daily sequence of publication, response, and measured load |
| `models.py` | neural forecasters, the convex response model (`Crowd`), other response models, the equilibrium solver (`prox`), and training |
| `methods.py` | operation over 180 days (`loop`) and all forecasting methods |
| `run.py` | settings of all methods and the main comparison |
| `robust.py` | changed conditions |
| `theory.py` | explained variance of the response model, map of the oscillation, solver |
| `realresponse.py` | response models for the two pricing trials |
| `outcomes.py` | load in the hours that the devices have chosen |
| `extra.py`, `extra2.py` | early updates; damped Chronos-2, earlier publication, other decision rules, missed broadcasts |
| `extra3.py`, `extra4.py` | convex network, linear response with Chronos-2, second provider; early updates of the evaluation, coordinator |
| `extra5.py`, `extra6.py` | price of the net load; ECHO + Chronos-2 and damped Chronos-2 under changed conditions |
| `extra7.py`, `extra8.py` | map with twelve classes; physically modeled devices, exchange with the devices, small shares |
| `extra9.py`, `extra10.py` | physically modeled devices at all shares, other historical forecasts, damping by weekday; neural response with Chronos-2 |
| `extra11.py`, `extra12.py` | errors of the two estimates of ECHO, forecasts 36 hours ahead, Chronos-2 with the published forecast as an input; learned change of the device load |
| `extra13.py`, `extra14.py` | steps of the solver; household curvature and symmetry, sequential replies, Chronos-Bolt with 42 days, normalization with past data |
| `collect.py`, `tables.py`, `figure_data.py`, `figures.py` | evaluation of the stored runs |
| `prepare_data.py`, `verify.py`, `run_all.sh` | data preparation, checks, complete sequence of commands |

The code and the stored files use shorter names than the article:

| Name in the code | Name in the article |
|---|---|
| `wrap Chronos-2`, `wrap X` | ECHO + Chronos-2, ECHO with X as the base forecaster |
| `Linear plug-in`, `Neural plug-in`, `Inverse optimisation` | linear response, neural response, inverse optimization |
| `Linear plug-in Chronos-2` | ECHO + Chronos-2 with the linear response in place of the device classes |
| `Damped updates`, `Damped Chronos-2 0.3` | damped iTransformer, damped Chronos-2 |
| `Yesterday`, `Last week` | previous day, same day last week |
| `Crowd`, crowd layer | convex response model with device classes |
| quiet load, fleet, share or `kap` | non-responsive load, device population, responsive share |
| `main0`, `main1`, `main2` | main comparison with the first, second, and third device population |
| `dev` | cases that were used for the selection of the settings |

## 7. Third-party material

The folder `fonts` contains four styles of the Inter typeface, which `figures.py` uses. The files `Inter-Regular.ttf`, `Inter-Italic.ttf`, `Inter-SemiBold.ttf`, and `Inter-Bold.ttf` were converted to TrueType, without the tables for kerning and other layout features, from the files `extras/otf/Inter-*.otf` of the official release 4.0 (https://github.com/rsms/inter/releases/tag/v4.0). Copyright 2016 The Inter Project Authors, SIL Open Font License, Version 1.1 (http://scripts.sil.org/OFL). `fonts/LICENSE.txt` is the unchanged license file of this release, and the copyright and license notices are also part of the font files. The data sets, the pretrained models, and the Python packages are not included and remain under the terms of their providers.
