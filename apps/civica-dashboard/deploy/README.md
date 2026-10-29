# Running the dashboard on a server

Two containers from one image work on one data folder:

* **service** (`civica-service`): fetches groundwater levels, weather and the
  ECMWF ensemble, runs the model, checks the alerts. If a refresh hangs for
  more than `max_refresh_minutes` (90), it exits and Docker starts it again.
* **dashboard** (`civica-dashboard`): the web page. It reads the same store and
  hands "refresh now" and newly added wells to the service through it.

The data folder holds three files and a cache:

| | what | from |
|---|---|---|
| `gwl.sqlite` | the store: measurements, forecasts, alert state, gwl-dist estimates, WatsonC's location list, and the ERA5 history of every grid cell with a candidate well (~180 MB) | `package` (below), then the service |
| `<model>.zip` | the model bundle: checkpoint, settings, the static tables and the scalers of the wells it trained on (~50 MB) | `package` |
| `service.yaml` | wells, models, alert mails | `package`, then edited on the server |
| `cache/` | what the service can download again: ERA5 month files, DMI / IFS / ENS extracts | the service |

No repository data is needed on the server.

| file here | what |
|---|---|
| `Dockerfile` | the image: dependencies as in `uv.lock`, torch as its CPU build |
| `Dockerfile.dockerignore` | sends only the code to the build |
| `compose.yaml` | the two containers, the data folder, the port, the health check |
| `env.example` | settings → copy to `.env` |

## What the server needs

* Linux on x86-64, **Docker Engine with the compose plugin ≥ 2.24**
  (`docker compose version`).
* 2 CPU cores, **4 GB RAM** (a forecast takes ~1.5 GB for a moment), ~4 GB of
  disk: ~2.5 GB for the image, ~250 MB of data, which grows by a few MB a month.
* Outgoing HTTPS. While running:
  * `api.calypso.watsonc.dk`: water levels and the location list;
  * `opendataapi.dmi.dk`: weather for the days ERA5 lacks;
  * `storage.googleapis.com`: ERA5 and the ECMWF forecasts, public buckets.

  For the build also: `pypi.org`, `files.pythonhosted.org`,
  `download.pytorch.org`, `github.com` (forecastlib), `ghcr.io`,
  `deb.debian.org`.
* No GPU, and no credentials for any data source. The only secret is the SMTP
  password, if alert mails are sent.

## Step by step

### 1. Package the data (on your machine)

```bash
uv run python -m civica_forecasting.package deploy-out/
```

This takes ~1 minute and writes `deploy-out/`:
* `gwl.sqlite`: a consistent snapshot of your store (safe while the local
  service runs), with the location list and the ERA5 history added;
* the model bundle;
* the gwl-dist estimates;
* `service.yaml`: your config with this folder's paths.

`deploy-out/` holds data: don't commit it.

### 2. Get the code onto the server (to build the image)

Commit and push the branch you want to run, then on the server:

```bash
git clone git@cau-git.rz.uni-kiel.de:inf/public/ag-tomforde/mspils/gems-dk.git
cd gems-dk && git checkout <branch>
```

The server needs read access to the repository (an SSH deploy key, or clone
over HTTPS with a token).

### 3. Copy the package to the server

```bash
ssh you@server 'sudo mkdir -p /srv/gwl && sudo chown "$USER": /srv/gwl'
scp -rp deploy-out/. you@server:/srv/gwl/
```

`-p` keeps the files' times. The estimates are imported keyed by them, so
without it they would be imported a second time.

From now on the server's store is the one that counts. Stop the local service,
or both will send the alert mails.

### 4. Settings in `/srv/gwl/service.yaml` (on the server)

* `wells`: the wells added on start; more can be added from the page.
* `alerts.mail`: `smtp_host`, `smtp_port`, `user`, `from`, `to`. Leave
  `smtp_host: null` to only log the alerts.
* `alerts.dashboard_url`: the address people will open, so the mails link to it.

The paths (`db`, `models`, `longrun`) are relative to `/srv/gwl`; leave them.

### 5. `.env` next to `compose.yaml` (on the server)

```bash
cd apps/civica-dashboard/deploy
cp env.example .env
```

* Set `GWL_UID` / `GWL_GID` to the output of `id -u` / `id -g` of the owner of `/srv/gwl`.
* Set `GWL_SMTP_PASSWORD` if mails are sent.
* Keep `GWL_BIND=127.0.0.1` unless the page sits behind a login (step 8).

### 6. Build and start

```bash
docker compose up -d --build
```

The first build takes ~5–10 minutes. Afterwards the containers start on every
boot (`restart: unless-stopped`).

### 7. Check it works

```bash
docker compose ps                  # both "running"; service "healthy" after its first check
docker compose logs -f service     # the refresh steps, one line each
docker compose exec service civica-health --config /srv/gwl/service.yaml
```

The first refresh takes ~5–10 minutes, because the cache starts empty: the
recent ERA5 months, the DMI history for each monitored grid cell (~1.5 min per
cell), the ECMWF ensemble run, and the record spans of all ~1,400 candidate
wells (weekly). Later refreshes take under a minute when there's nothing new.
`civica-health` prints `ok` once every step has succeeded and the first alert
check has run.

Test the mail settings with:

```bash
docker compose exec service python -m civica_forecasting.alerts \
    --config /srv/gwl/service.yaml --test-mail
```

### 8. Open the page

The dashboard listens only on the server itself (`127.0.0.1:8050`) because it
has no login. You have two options:

* **For yourself**, through an SSH tunnel:
  ```bash
  ssh -L 8050:127.0.0.1:8050 you@server
  ```
  then open http://localhost:8050.
* **For others**, behind a reverse proxy with a login and HTTPS, on the same
  server. For example with Caddy, after `caddy hash-password` for the password:
  ```
  gwl.example.org {
      basic_auth {
          gwl <hash>
      }
      reverse_proxy 127.0.0.1:8050
  }
  ```

## Later

* **Update the code**:
  ```bash
  git pull
  cd apps/civica-dashboard/deploy
  docker compose up -d --build
  ```
* **A new model**:
  1. Locally:
     ```bash
     uv run python -m civica_forecasting.bundle export <run_dir> new.zip
     ```
  2. `scp -p` the zip to `/srv/gwl/`.
  3. Point `models` in `service.yaml` at it.
  4. `docker compose restart service`.
* **New gwl-dist estimates**: `scp -p` the two parquet files into
  `/srv/gwl/estimates/`. The next refresh imports them, and the earlier
  estimates stay in the store.
* **Back up** `gwl.sqlite`, the only file that can't be rebuilt. This is safe
  while the containers run:
  ```bash
  docker compose exec service python -c "import sqlite3; sqlite3.connect('gwl.sqlite').backup(sqlite3.connect('backup.sqlite'))"
  ```
* **Watch it**:
  * `docker compose ps` shows `unhealthy` when anything is stale.
  * The page shows the same in its red banner.
  * The refresh log is at the bottom of the left panel.
