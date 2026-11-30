# Quiet Parks

A recommender for the best times to visit U.S. National Park Service sites: weeks with comfortable weather and
fewer visitors than the park's peak season. CIS 635 (Data Mining) project, Fall 2026.

- **Best weeks for a park:** choose a region, a park (any of the matched NPS units) and a year; get the quietest 7-day trips whose
  weather met your limits in most past years.
- **Best parks for my dates:** choose a region and a start date (the trip lasts 7 days); get the parks with the
  fewest visitors relative to their peak season whose weather met your limits.
- **Your comfortable weather:** daily high range (default 50-70 F), most rainy days and most snowy days in the
  7 days, plus advanced settings.

The app runs free on Hugging Face Spaces. GitHub Actions tests every push and deploys `main` to the Space.

## How it fits together

```
Google Colab (data in Google Drive)                        GitHub                        Hugging Face
01 data + EDA -> park_month.parquet, weather_daily.npz      this repository               static Space
02 models, validation -> app_data.zip  --(you copy)-->      data/ --(Actions: tests,  -->  site/ + site/data/
                                                            build_site.py, deploy)
```

The two notebooks are stored with their outputs from the last full run, so GitHub shows every table and figure.

| Path | What it is |
|---|---|
| `notebooks/01_data_and_eda.ipynb` | NPS visits + NPS API + NOAA GHCN-Daily: download, cleaning, station matching, park-month table, daily weather arrays; EDA and the three hypotheses |
| `notebooks/02_models_and_validation.ipynb` | Outliers, k-means seasonal types, crowd-model selection and test, monthly-to-daily smoothing, recommender backtest, export of `app_data.zip` |
| `recommender.py` | Every recommendation rule; notebook 02 contains an identical copy (a test checks this) |
| `site/` | The static website (`engine.js` is a JavaScript port of `recommender.py`) |
| `data/` | Files written by notebook 02 (you add them) |
| `scripts/build_site.py` | Packs `data/` into the website's compressed data files (`site/data/`) |
| `scripts/deploy_space.py` | Uploads the website to the Space in one commit (run by GitHub Actions) |
| `scripts/sync_notebook.py` | Copies `recommender.py` into notebook 02 |
| `.github/workflows/deploy.yml` | Runs the tests on every push and pull request; deploys `main` |
| `tests/` | Unit tests of the rules, app smoke tests, deploy test, notebook-sync and ASCII checks |

## Step 1: Build the data in Colab

Both notebooks keep their data in `MyDrive/cis-635-project/` and use the years 1979-2019 and 2023-2025.

1. Open `notebooks/01_data_and_eda.ipynb` in Colab (upload it to Drive, or File > Open notebook > GitHub) and run
   all cells. It needs `NPS_API_KEY` in Colab Secrets. The first run downloads about 120 MB plus a few hundred
   station files; later runs reuse the cache in Drive.
2. Open `notebooks/02_models_and_validation.ipynb` and run all cells. It writes
   `MyDrive/cis-635-project/app_data.zip`.
3. Download `app_data.zip` from Google Drive and unzip it into this repository's `data/` folder:

```bash
cd ~/path/to/quiet-parks
unzip -o ~/Downloads/app_data.zip -d data/
```

If you change `recommender.py`, run `python scripts/sync_notebook.py` so notebook 02's `%%writefile recommender.py`
cell holds the same code and the backtest evaluates what the website runs. `tests/test_repo.py` fails otherwise.

## Step 2: One-time setup of GitHub and Hugging Face

Both are free.

1. **Hugging Face:** create an account at https://huggingface.co/join. Then go to Settings > Access Tokens >
   Create new token, choose type **Write**, and copy the token.
2. **GitHub:** create an account at https://github.com/signup if you do not have one, then create a new
   **public** repository, for example `quiet-parks` (no README, so the first push is clean).
3. In the GitHub repository go to Settings > Secrets and variables > Actions:
   - **Secrets** tab > New repository secret: name `HF_TOKEN`, value = the Hugging Face token.
   - **Variables** tab > New repository variable: name `HF_SPACE`, value = `your-hf-username/quiet-parks`.
4. Push this folder (with `data/` filled in):

```bash
cd ~/path/to/quiet-parks
git init -b main
git add .
git commit -m "Quiet Parks recommender"
git remote add origin https://github.com/your-github-username/quiet-parks.git
git push -u origin main
```

5. Open the repository's **Actions** tab: the workflow runs the tests, then creates the Space (first run) and
   uploads the app. The app is at `https://huggingface.co/spaces/your-hf-username/quiet-parks` a minute or two
   after the deploy job finishes.

After that, every push to `main` redeploys. Pull requests only run the tests.

## Run it on your Mac

```bash
conda create -n quiet-parks python=3.12 -y
conda activate quiet-parks
pip install -r requirements-dev.txt
pytest -q                                      # tests
python scripts/build_site.py                   # data/ -> site/data/
python -m http.server 8000 --directory site    # then open http://127.0.0.1:8000
```

## Method in short

- **Training data:** NPS monthly recreation visits for 1979-2019 and 2023-2025 (COVID years 2020-2022 left out).
  Shutdown months, missing values, unexpected zero months and outliers (per-park robust z-score > 3.5 on the
  month's deviation from its seasonal normal and its year's level, scaled by the median absolute deviation) are
  not used for learning.
- **Seasonal types:** k-means on each park's 12-month visit profile; the type is shown in the app.
- **Crowds:** each park's ln(visits per day) is split into a yearly level and a seasonal index. Several
  forecasters of next years' seasonal index (long-run mean, recent years, exponential weights, last year) and ML
  models combining them (ridge, gradient boosting) are compared with forward-chaining validation (2005-2014) and
  tested on 2015-2019 and 2023-2025, always from data ending two years before the target year. The forecast is
  turned into a smooth daily curve with a mean-preserving smoother; a trip's crowd level is its mean as a percent
  of the park's busiest week.
- **Weather:** for each past year, a 7-day trip meets the limits if the daily high is in range on enough days and
  there are no more rainy or snowy days than allowed (station within 25 miles, NOAA GHCN-Daily). The share of
  past years that met all limits is the trip's weather score.
- **Ranking:** trips with the park open on all 7 days and a weather score at or above the threshold (default
  50%) are sorted from quietest to busiest. If none qualifies, the closest trips are shown with the limit they
  missed most often.
- **Backtest:** for each park and test year, weeks recommended from earlier data are checked against what
  actually happened (crowds and weather), against random, peak-season, weather-only and crowds-only strategies.

Limitations: visits are monthly (no weekday or holiday effects); a station up to 25 miles away can differ from a
park's high country; forecasts describe seasonal patterns, not one-off events.

## Data and licenses

- NPS Visitor Use Statistics data package (monthly recreation visits, 1979-2025): CC0 1.0.
- NOAA GHCN-Daily (daily station records): U.S. public domain.
- NPS Data API (park names, designations, coordinates): free API key. Keep the key in Colab Secrets
  (`NPS_API_KEY`); never commit it.
