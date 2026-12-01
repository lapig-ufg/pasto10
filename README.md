# Pasto10

**Multi-agent decision-support tool for pasture management, built on the [Semente](https://github.com/lapig-ufg/semente) framework and powered by maps from the Global Pasture Watch and Time2Graze initiatives.**

---

## About

Pasto10 is a decision-support system that combines multi-agent AI with satellite-based pasture maps to help ranchers and pasture managers around the world monitor, diagnose, and improve their pasturelands. Instead of navigating dashboards and map layers, users converse with an assistant that interprets the data for them, answers questions about specific areas and places, and turns map indicators into practical management recommendations.

The project is a **showcase and reference implementation of [Semente](https://github.com/lapig-ufg/semente)**, the multi-agent AI chat framework for land use and agriculture. Just as Pasto Legal (LAPIG/UFG's WhatsApp assistant for pasture diagnostics) was the seed from which Semente was extracted, Pasto10 demonstrates how the framework grows into a new domain — in this case, one grounded in Global Pasture Watch and Time2Graze map products.

## Data

Pasto10's knowledge comes from maps produced in the context of two initiatives:

- **Global Pasture Watch** — a global collaboration delivering the first open, satellite-derived maps of pastureland extent, condition, and productivity. These layers tell us where pastures are and how degraded or vigorous they are.
- **Time2Graze** — an initiative advancing temporal analysis of grazing lands, including pasture dynamics over time series that support management decisions.

Pasto10 reads these maps through Google Earth Engine:

| Years | Source | How it is used |
| --- | --- | --- |
| 2000-2022 | Global Pasture Watch grassland classes (`ggc-30m/v1/grassland_c`, 30 m) | Used as published: cultivated grassland, natural/semi-natural grassland and non-grassland. |
| After 2022 | [Google Satellite Embedding](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) (AlphaEarth, 10 m) | No published v1 map exists: a Random Forest (100 trees, 300 samples per class and year, fixed seed) is trained on the fly, around the registered area, with the Global Pasture Watch v1-1 classes of the three previous years (2023 uses 2020-2022, 2024 uses 2021-2023, later years use 2022-2024) and the embedding of the same years, then applied to the embedding of the requested year. |

This is a demonstration of how to combine global datasets, not a production-grade product: each country would improve it with its own policies and registries. Cells that Global Pasture Watch leaves without data are counted as non-grassland, so the analyzed area equals the whole registered area.

When no year is given the tools use 2022, the latest published Global Pasture Watch v1 map; a later year must be requested explicitly and always returns an experimental estimate. Pasture area is the sum of cultivated and natural/semi-natural grassland, in hectares inside the registered area. Time2Graze is used by the biomass tools (below), not by the pasture tools.

### Validation of the post-2022 estimate

The v1-1 collection has labels for 2023 and 2024, so the estimate can be checked against official maps (`tools/benchmark_pasture.py`, 27 sites of 2 km radius on all continents, never training on the evaluated year, pasture versus not pasture at 30 m):

| Design | Accuracy | F1 (pasture) | Median relative error of pasture ha | Mean relative error |
| --- | --- | --- | --- | --- |
| Single year (2022) labels | 0.88 | 0.79 | 0.13 | 0.41 |
| Three previous years (adopted) | 0.90 | 0.83 | 0.10 | 0.46 |

(Relative error is `|estimate - official| / max(official, 2% of the area)`.) The three-year window improved accuracy, F1 and the median error, but the mean relative error got worse (0.41 to 0.46) because a few areas deviate strongly. On average the estimate agrees with the official map on about 90% of the pixels, but individual areas deviate strongly (for example a wetland mosaic in the Argentine Pampas: official 29 ha, estimate about 310 ha; on the 15 fixed test properties, Queensland 2023 was the worst case: official 896 ha, estimate 86 ha). Pooling several years, balancing classes differently, larger training regions and regularization were also tried: none beat the three-year window by a clear margin, so the simpler design was kept. On the 15 fixed test properties the mean accuracy was 0.88 and the median relative error 0.09. The classifier can also report small amounts of pasture where there is none in arid or urban areas (for example about 4 ha in a 1 km buffer and about 61 ha in a 2 km buffer in the Atacama desert in 2023). The estimate is therefore good as an order of magnitude and never as a measurement; for this reason the default year stays 2022 and the figures of 2022 and of later years must not be compared as a trend (different source and resolution, 30 m versus 10 m).

### Masked pixels of Global Pasture Watch

Global Pasture Watch leaves its class band masked where its model did not run (water, bare ground, dense urban areas). `tools/check_gpw_mask.py` compares those pixels with ESA WorldCover 2021 over 27 buffers on all continents: 74.5% of the masked pixels are built-up, bare, snow or water, 1.6% are WorldCover grassland, and only 1.0% of all WorldCover grassland is masked; the remainder is tree, shrub or cropland. Masked therefore means not grassland, and Pasto10 counts it as class 0.

### Biomass (dry-matter production)

`generate_biomass_map` and `get_biomass_total` report the dry-matter production of the pasture of a registered area: mean (t DM/ha) and total (t DM). The figures are the accumulated production of a period, not standing biomass nor available forage, and they say nothing about stocking capacity.

| Request | Source | Resolution |
| --- | --- | --- |
| No year, no month | The most recent data available for the area: the latest month of the Time2Graze range when Time2Graze has images and productive pasture over the area (flagged partial when the month is incomplete); otherwise the latest annual Global Pasture Watch year (2025), and the answer says so | 10 m or 30 m |
| A year from 2000 to 2025 | Global Pasture Watch annual productivity (`ggpp-30m/v1-1/ugpp_m`, band `gc_m2`), that year | 30 m |
| A month (with or without year) | Time2Graze productivity (`projects/wri-lcl-time2graze/assets/ugpp_prod_10m_v1`, band `ugpp`), average of the images of the month times its days | 10 m |
| A year after 2025 | Time2Graze accumulated over the part of the year with data (the real period and number of days are reported) | 10 m |

The source is chosen for the whole area, never pixel by pixel, and an explicitly requested year or month outside the coverage is served with the nearest edge of it (the oldest available period for earlier requests, the most recent for later ones) and the answer states the period actually used, that it differs from the request and the coverage (a month inside the Time2Graze range with no image over the area is walked back, at most 12 months and never before the first covered month, to the nearest earlier month that has one, and to the latest annual figures when none does; the answer says so); the request without year and month falls back (Time2Graze to annual) because it asks for "the latest available". The same rule applies to pasture years (before 2000 gives 2000, after the latest year with data gives that year); weather is not affected. The decision is cached per area and Time2Graze end day for a day. Time2Graze covers only recent months (currently a few recent months, discovered dynamically and cached for a day) and only part of the world, so many areas have no monthly data. Pasture pixels are those of the Global Pasture Watch grassland map (`ggc-30m/v1/grassland_c`, masked pixels counted as not grassland); that map ends in 2022, so later periods use the 2022 mask and say so. An area with less than 1% of productive pasture returns no figures.

Productivity (gC/m²) becomes dry matter with a single constant, `DRY_MATTER_PER_GC_M2 = 0.0135` t DM/ha per gC/m² (0.50 light-use efficiency x 2.7 carbon-to-dry-matter x 0.01 unit conversion). It is a general approximation calibrated for cultivated tropical pastures; elsewhere read it as an order of magnitude. Annual and monthly figures, and Global Pasture Watch and Time2Graze figures, must not be compared with each other.

### Biomass video

`generate_biomass_video` animates the evolution of the dry-matter production of a registered area over the satellite image, with one fixed color scale across the frames (from the lowest 2nd percentile to the highest 98th percentile of all frames) and the reference period written on each frame. The mode is chosen by the data, never by the user:

- **Monthly** (Time2Graze): when at least two recent months over the area have at least 10 covered days and images; each frame is a monthly equivalent (mean daily production times the days of the calendar month), and a month only partly covered in time is scaled and marked with `*`, and a month whose Time2Graze images cover less than 25% of the grassland of the area is skipped (the share of the grassland with data is reported in `data_coverage`).
- **Annual fallback** (Global Pasture Watch): otherwise (also when the monthly frames have no productive pasture, for example in a cold season) one frame per year for the last 10 years (`years` sets 2 to 12); this fallback is not monthly and the tool says so.

The pasture mask and the dry-matter conversion are the ones of the biomass tools (`ggpp-30m/v1-1/ugpp_m`, grassland mask `ggc-30m/v1` capped at 2022), a deliberate deviation from the `ggpp-30m/v1` collection named in the issue so that all biomass products share one dataset. The frames are encoded to an H.264 yuv420p MP4 (640x640, last frame held about 2 s) with `ffmpeg` (found in `PATH` or through `FFMPEG_PATH`; `Dockerfile.base` installs it); without it the tool answers that the encoder is unavailable. At most 24 frames, 90 s deadline, finished videos cached per process.

### PDF bulletin

`generate_area_bulletin` consolidates a registered area into a shareable PDF (1-2 pages, built with `reportlab`): location and map, pasture map and area (2022), dry-matter production map and totals (the most recent data available for the area), method notes and the data and basemap attributions. It reuses the cached statistics of the pasture and biomass tools (no new Earth Engine measurement), but the maps and basemap tiles are drawn again for every bulletin, which takes about 10-25 seconds. If one section has no data (for example an area without pasture) it is shown as "not available" and the answer is partial; with nothing available no PDF is produced. All the labels of the PDF live in `tools.yml` (`report_tools`). The text is rendered in Latin-1 (covers English, Spanish, Portuguese and other Western European languages); characters outside it show as `?`.

### Animal units (skill)

The `ua-calculator` skill (`domain/skills/livestock/ua-calculator/SKILL.md`) teaches the agent to compute Animal Units, the actual stocking rate and the carrying capacity of a registered pasture from the dry-matter production returned by `get_biomass_total`, using the calculator tools: 1 AU = 450 kg live weight, intake of 2.5% of the live weight per day, a protection factor of 2 (about 4.1 t DM/AU/year of demand, 8.2 with protection) and the productive pasture hectares. Short Time2Graze periods are annualized with `365 / days covered` (never by multiplying a month by 12) and the user is warned that this extrapolates a short period. The assumptions are declared in every answer and can be overridden; the result is an order of magnitude, not a recommendation.

### Weather (Open-Meteo)

Five tools query [Open-Meteo](https://open-meteo.com/) for the center of a registered area, always in the timezone of the area (`timezone=auto`; the local "today" comes from the `utc_offset_seconds` of the response): `get_monthly_precipitation_forecast` (seasonal, up to 7 months), `get_daily_precipitation_forecast` (one day up to about 33 days ahead, ensemble median and quartiles from `ncep_gefs_seamless`, falling back to `gem_global`), `get_rain_season_onset_forecast` and `get_dry_season_onset_forecast`, and `get_temperature_forecast` (up to 16 days). No API key or extra dependency is needed (`requests` with retries); responses are cached for an hour per rounded coordinate. Weather data by Open-Meteo.com (CC-BY 4.0).

The season onset is a simple global heuristic, for demonstration: the 30-day rolling rainfall total of each ensemble member, median over the members; the area starts wet when the last 30 days had at least 60 mm; the rainy season starts when the total stays above 60 mm for 7 days and the dry season when it falls below 30 mm, each only from the opposite state (`domain/services/geospatial/season_forecast.py`). It suits regions with a marked wet/dry cycle, and seasonal forecasts have low skill.

### Caches

Results are cached per process (areas, trained forests and the latest embedding year for an hour), and concurrent requests for the same geometry and year compute only once. Because the forest is not bit-for-bit reproducible, the first estimate of a year is kept until the process restarts. Set `PASTO10_CACHE_DIR` to a writable directory to also keep results on disk between runs (off by default; entries are keyed by geometry, year, source and method version).

Both map portfolios are developed with contributions from [LAPIG/UFG](https://lapig.iesa.ufg.br/), the Image Processing and Geoprocessing Laboratory of the Federal University of Goiás, which maintains this repository.

## How the area is chosen

Pasto10 offers three ways to register an area:

1. **Approximate circular buffer around a coordinate.** The user gives the coordinate either typed (latitude and longitude in decimal degrees, or degrees-minutes-seconds that the assistant converts) or as a **Google Maps location link**, and, optionally, a radius from 50 to 1000 m (default 500 m). `start_buffer_registration_by_coordinate` (typed coordinate) and `start_buffer_registration_by_url` (link) build the circle, show it over a satellite basemap with its area, and the conversation goes **pending** (the user confirms or rejects it) then **final** (the user names it) and the area is registered.
2. **A boundary provided by the user**, as GeoJSON text pasted in the chat or as an attached geospatial file (shapefile `.zip`/`.rar`, KMZ, KML or GeoJSON). `register_polygon` validates the document with hardened limits and registers it as a **rural property**; a file with several polygons (paddocks) is united into one property, because the analysis tools work on one area at a time.
3. **A transect line** between two coordinates, used to estimate the property totals from the mean measured along the line. `start_transect_registration_by_coordinates` builds the line and shows it over the basemap; after the confirmation the user gives a name and the total area of the property in hectares. The pasture and dry-matter amounts extrapolate the mean measured along a one-pixel-wide corridor to that total area. A transect is a sampling line, not a boundary.

A new area sent while another is pending replaces it.

**Several polygons are one property.** A pasted GeoJSON with several polygons (a `FeatureCollection` or a `GeometryCollection`, up to 20 features) becomes one `MultiPolygon`, their union, exactly like a geofile; touching polygons merge into one. The area and vertex limits apply to the total, not to each polygon, and a small invalid polygon (for example a bow-tie) is still repaired.

**Area names.** The name given at registration is stripped, inner spaces are collapsed, and it must be one line of at most 60 characters; an empty, too long or multi-line name is refused (`invalid_name`) and nothing is saved. A name already used by a registered area (compared ignoring case) is refused too (`duplicate_name`), and the assistant asks for another one. Both checks apply to `confirm_registration` and `complete_registration`, and the texts are in `domain/prompts/tools.yml`.

**Shared locations.** A message that carries exactly one latitude/longitude pair as plain text, including a location pin shared in a chat app (which may arrive as "I want to register my property at coordinates Lat: -33.0 Long: -56.0."), is treated as a coordinate: the assistant calls `start_buffer_registration_by_coordinate` in the same reply with the default radius and never calls the circle "your property". The rule does not cover two coordinate pairs (a transect, `start_transect_registration_by_coordinates`), pasted GeoJSON or an attached file (`register_polygon`) or a Google Maps link (`start_buffer_registration_by_url`, which never extracts the coordinate itself). The rule is the single `coordinate_share_rule` key in `domain/prompts/agents.yml`; `get_instructions` appends it to every state (default, pending and final), so editing that one text customizes all of them.

**Registering by Google Maps link.** In Google Maps, press and hold the spot (or open the place), choose Share and paste the link in the chat, for example `Register https://www.google.com/maps/place/Pampa/@-33.0,-56.0,14z with a 300 m radius` (a short `maps.app.goo.gl/...` link from the Share button works the same way). Supported links: `/maps/place/.../@lat,lon,zoom`, pin data (`!3dLAT!4dLON`), `?q=lat,lon`, `?ll=lat,lon`, `?query=lat,lon`, `/maps/search/lat,lon`, `q=loc:lat,lon`, a bare `@lat,lon`, comma written as `%2C`, and short links (`maps.app.goo.gl`, `goo.gl/maps`, `g.co`). A link that only names a place (no coordinate) is refused and the user is asked for another link or the coordinates: the place is never geocoded. The link is just another way to give the buffer center.

*Security limits of the link.* Only `https` links on Google hosts (`google.*`, `maps.google.*`, `maps.app.goo.gl`, `goo.gl`, `g.co`) are accepted. Short links are resolved by following at most 5 redirects by hand, checking the host again at every hop, with a 3 s connect and 5 s read timeout and without downloading any response body; IP addresses, `localhost`, other ports, credentials in the URL and third-party hosts are never contacted. Network failures only produce a generic message to the model. The code is `domain/services/geospatial/maps_url.py`.

The circle is an approximate area, not a property boundary, and the assistant labels it that way ("approximate circular area") and never calls it "your property" or "your farm". The circle is produced by Semente's `BufferSource` (`semente.property_sources`, a universal source that needs no data); `domain/services/geospatial/candidate.py` adapts its candidate to the `Feature` used by the rest of the app.

A boundary provided by the user is the only real property boundary the demo accepts: it is labeled "rural property boundary (provided by the user)" and is converted to the same `Feature` (`polygon_candidate_to_feature`). The input is treated as hostile: at most 1 MB for pasted GeoJSON (25 MB for an attached file), limits on features, rings and vertices checked on the raw JSON, finite lon/lat coordinates only, an area limit (`PASTO10_MAX_POLYGON_HA`), and all shapely work in a child process killed after a few seconds. A transect is a sampling line, not a boundary, and the amount tools report it that way. Registry lookups and third-party boundary data are not included: the demo still works anywhere in the world without depending on any national registry.

## Adapting Pasto10 to your country

Pasto10 is a showcase: the global datasets (Global Pasture Watch, Time2Graze, Google Satellite Embedding, Open-Meteo) work anywhere, but every country has better local data and rules. To adapt it:

1. **Plug in your own source of areas.** Today Pasto10 builds the circle straight from Semente's `BufferSource` inside `build_buffered_area` (`domain/services/geospatial/geometry.py`, called by `_build_buffer_candidate` in `domain/tools/property_tools.py`); it does **not** read Semente's source registry or the `property_sources` list of `semente.yaml`. To use your country's property registry (a rural environmental registry, an agricultural parcel system, a cadastre), in this order:
   1. Implement Semente's `PropertySource` contract (`find_by_point` and `find_by_id`, returning `PropertyCandidate` objects with the GeoJSON geometry, area and neutral `warnings` keys).
   2. Call `register_source("registry", YourFactory)` when the domain is imported (for example in `domain/__init__.py`).
   3. Change the code to use it: replace the `BufferSource` call in `build_buffered_area` / `_build_buffer_candidate` with `get_source("registry").find_by_point(...)` (or iterate `enabled_sources()`). Adding `property_sources: [registry]` to `semente.yaml` only has an effect once the code reads the enabled sources.
   4. Write your own candidate-to-`Feature` adapter. `candidate_to_feature` (`domain/services/geospatial/candidate.py`) is for the buffer only: it reads `attributes["radius_m"]` and fixes `feature_type` to `buffer_area`; `polygon_candidate_to_feature` adapts a user-provided boundary. Yours must use another `feature_type` with its label in `feature_type_names` (`agents.yml`), and you must replace the buffer-specific pieces, `_origin_label("buffer_area")` in `property_tools.py` and `note_approximate_area` in `domain/utils/tool_utils.py`.
   5. Have the tool translate `PropertySourceError` (`unavailable`, `timeout`, `not_found`, `urban_area`) into messages for the user, and add the corresponding texts to `domain/prompts/tools.yml`.

   The confirmation image, the pending state and the confirm, name and cancel tools then work unchanged. List a new tool in the starters of `domain/agent.py`, describe it in `tools.yml` and say when to call it in `agents.yml`. The Semente guide for the contract and the registry is `docs/guide/property-sources.md`, available when the Semente pull request `feat/property-source` is accepted (today it is on the `feat/property-source` branch: <https://github.com/lapig-ufg/semente/blob/feat/property-source/docs/guide/property-sources.md>; it moves to `develop` after the merge). To accept another link format, extend `domain/services/geospatial/maps_url.py` and keep the host validation on every redirect.
2. **Adjust the language and the rules.** Set `language` in `semente.yaml` and translate or edit `domain/prompts/agents.yml` and `tools.yml` (all text the model sees lives there, including the labels in `feature_type_names`); add the legal or policy wording of your country to the terms of use.
3. **Swap national datasets where they are better**, keeping the same tool contracts: land use and pasture maps (`domain/services/geospatial/pasture.py`), productivity and biomass (`biomass.py`), weather and season rules (`weather.py`, `season_forecast.py`), and the stocking assumptions of the animal-unit skill (`domain/skills/livestock/ua-calculator`).
4. **Keep what is generic**: the conversation states (pending, final), the Feature model, the maps, PDF bulletin and video, the cache layer and the tests; run `uv run pytest` after each change.

## Getting started

Install the dependencies with `uv sync --frozen` and run the tests with `uv run pytest` (offline). The pasture tools query Google Earth Engine, so they need the `GEE_*` variables described below.

### Running the chat locally

A step-by-step guide (requirements, Earth Engine credentials, running, testing and troubleshooting) is in [docs/RUNNING.md](docs/RUNNING.md).

The chat UI is the Streamlit chat that ships with Semente, wrapped by `app/streamlit_app.py` (Semente is not modified; `app/frontend.py` documents what is adapted). Semente 0.4 ships an English interface; Pasto10 keeps its own wording for a few labels and the debug panel starts closed. Copy `.env.example` to `.env`, fill in `GOOGLE_API_KEY` and the `GEE_*` variables (`GEE_KEY_FILE` as an absolute path), then run:

```
scripts/run_local.sh
```

The script reads only `GOOGLE_API_KEY` and `GEE_*` from the env file (pass another file as the first argument), runs with SQLite and starts `streamlit run app/streamlit_app.py` on port 8501 (`PORT=8600 scripts/run_local.sh` to change it; extra arguments are passed to Streamlit). Open http://localhost:8501 (or your `PORT`) and enter anonymously. `docker compose up --build` runs the same Streamlit entrypoint on port 8501 with the whole `.env` loaded, not only the variables above (unlike `scripts/run_local.sh`); the image holds no credentials (see "With Docker" in [docs/RUNNING.md](docs/RUNNING.md)).

**Quick tests with the 15 test properties.** Once signed in, the sidebar has a "Test properties" box: pick one of the properties of the table below and click "Use this property". It is registered in your session right away: a circular area (buffer) with the radius of the property, and, outside production (`APP_ENV` other than `production`), onboarding is completed automatically (terms accepted and a test persona), so you can go straight to "show the pasture map" or "biomass of the last years". If the direct registration is not possible, the button sends a chat message asking the assistant to register it. Property data comes from `domain/data/test_properties.json`. The picker, the automatic onboarding and the "Debug Mode" toggle exist only when `APP_ENV=development` is set explicitly (`scripts/run_local.sh` and `compose.yaml` set it; the Dockerfile does not) or `PASTO10_TEST_PICKER=1` opts the picker in; a missing `APP_ENV` leaves them off.

To register your own property instead, type its coordinates in the chat, for example `Register my farm at latitude -33.0, longitude -56.0 with a 1000 m radius`, paste a Google Maps location link of the spot, attach a geospatial file (shapefile `.zip`/`.rar`, KMZ, KML or GeoJSON) or paste GeoJSON of its boundary. For a line sampling, give two coordinates and ask for a transect; after confirming the line you will be asked for a name and the total area of the property in hectares. Then ask for the pasture map, biomass, a bulletin, a video, weather or a stocking-capacity estimate. Maps, the video and the bulletin are not available for a transect; use `get_pasture_area` and `get_biomass_total`, which report estimates for the whole property from the line mean.

This chat is a demo front end for a few users in one Streamlit process: registrations and agent turns of the same session are serialized with a per-session lock (different sessions never block each other), which does not protect several processes on one database.

The front end wraps the Semente chat by matching its English UI strings, so it depends on the Semente revision locked in `uv.lock` (`semente-agents` 0.4.1 at the git commit pinned in `uv.lock`; install with `uv sync --frozen`). The dependency points at the `feat/property-source` branch of Semente, which is provisional until its pull request is accepted; `pyproject.toml` then moves to `develop` or a release. When you update that revision, run `uv run pytest tests/test_streamlit_app.py`: a test fails if any customised label no longer exists in the installed Semente web app. Semente 0.4.1 lets the chat upload map files (zip, kmz, kml, geojson); Pasto10 extends the accepted types with shapefiles and converts them through Semente's input step, so an attached boundary and a pasted GeoJSON follow the same registration path. The manifest keeps Semente 0.4's terms gate disabled (the text remains in `domain/terms.md`) and enables its opt-in guardrail chain (`domain/guardrails.py`).

| Name | Country | Latitude | Longitude | Profile |
| --- | --- | --- | --- | --- |
| Goiás | Brazil | -15.5 | -47.5 | Cultivated pasture in the Cerrado, mixed with cropland and shrubland |
| Llanos de Moxos | Bolivia | -14.0 | -65.5 | Seasonally flooded natural savanna grassland of the Beni (Llanos de Moxos) |
| Chiquitania | Bolivia | -15.5 | -60.5 | Cultivated pasture mixed with dry forest in the Chiquitania (Santa Cruz) |
| Chaco | Paraguay | -22.5 | -59.5 | Cultivated pasture of the Paraguayan Chaco cattle belt |
| Llanos Orientales | Colombia | 4.5 | -72.0 | Savanna of the Llanos Orientales with cultivated and natural grassland and gallery forest |
| Cajamarca | Peru | -7.0 | -78.3 | High-altitude natural pasture of the Andes (above 3000 m) |
| Pampa Humeda | Argentina | -36.0 | -60.0 | Mosaic of cropland and natural grassland of the humid Pampas |
| Pampas | Uruguay | -33.0 | -56.0 | Natural temperate grassland (Pampas) used for grazing |
| Aysén | Chile | -45.6 | -72.1 | Cultivated pasture and grass steppe of the Aysén valleys (Chilean Patagonia) |
| Llanos de Apure | Venezuela | 7.5 | -69.0 | Flat natural savanna grassland of the Venezuelan Llanos |
| Kansas | United States | 38.5 | -99.0 | Cropland and rangeland mosaic of the Great Plains |
| Kenya | Kenya | -2.0 | 37.0 | Savanna rangeland with shrubs and grasses |
| Queensland | Australia | -27.5 | 150.0 | Improved pasture and woodland in the Australian savanna belt |
| Lima | Peru | -12.05 | -77.04 | Negative control: dense urban area |
| Atacama | Chile | -23.5 | -69.0 | Negative control: hyper-arid desert |

## Configuration

### Google Earth Engine

The pasture map and area tools need an Earth Engine project and a service account (see `.env.example`):

- `GEE_PROJECT` — Google Cloud project registered for Earth Engine.
- `GEE_SERVICE_ACCOUNT` — service account e-mail.
- `GEE_KEY_FILE` — path to the service account JSON key (keep it out of version control).

Earth Engine is initialized lazily on the first pasture request, never at import. Without these variables the tools answer that the satellite data service is unavailable.

### Test properties and end-to-end tests

`domain/data/test_properties.json` (also behind the sidebar picker; used by the pasture, biomass, weather, bulletin and video e2e tests; loader `tests/fixtures/global_properties.py`) fixes 15 properties with emphasis on South America and a few global references: cultivated pasture (Goiás in Brazil, the Bolivian Chiquitania, the Paraguayan Chaco, the Colombian Llanos, Chilean Aysén, Queensland), natural grassland and savanna (Bolivian Llanos de Moxos, Venezuelan Llanos, Uruguayan Pampas, Kenya), high-altitude pasture (Peruvian Andes), mosaics (Argentine humid Pampas, Kansas) and two negative controls (Lima, the Atacama desert). The e2e test checks that each point really has its described profile against independent assets (GPW v1, ESA WorldCover, SRTM elevation).

`uv run pytest` skips the real Earth Engine tests. The e2e files are `test_pasture_e2e.py`, `test_biomass_e2e.py`, `test_biomass_video_e2e.py`, `test_weather_e2e.py`, `test_bulletin_e2e.py`, `test_fallback_e2e.py`, `test_ua_skill_e2e.py` and `test_generalist_e2e.py` (see [docs/RUNNING.md](docs/RUNNING.md) for what each one checks). With the `GEE_*` variables exported run:

```
uv run pytest -m e2e -s                                # everything (139 tests in 8 files)
uv run pytest -m e2e -s tests/e2e/test_weather_e2e.py  # weather tools (no Earth Engine needed)
uv run pytest -m e2e -s tests/e2e/test_biomass_e2e.py  # biomass tools on the 15 properties, prints a summary table
uv run pytest -m e2e -s tests/e2e/test_generalist_e2e.py -k tools_over   # the 15 properties, prints a summary table
uv run pytest --collect-only -m e2e -q                 # list every e2e test
PASTO10_E2E_OUT=/some/dir uv run pytest -m e2e -s      # also saves the generated maps
uv run python tools/benchmark_pasture.py --designs slide3 --out bench.jsonl   # validation against v1-1
```

### Basemap providers

The confirmation image of a registered area is drawn over a tile basemap, configured by environment variables (see `.env.example`):

- `PASTO10_BASEMAP_PROVIDERS` — providers tried in order (default `esri,osm`). Unknown names are ignored with a warning; an empty value or `none` disables the basemap and the image uses a neutral background.
- `ARCGIS_API_KEY` — optional [ArcGIS Location Platform](https://location.arcgis.com/) API key. When set, Esri tiles are requested from the authenticated basemap endpoint. Pasto10 masks the key in its own log messages, but avoid enabling DEBUG logging for urllib3 in production, as it would log request URLs including the token.

Terms of use:

- **Esri World Imagery** — without an API key the public tile service is used, whose use is governed by the [Esri terms of use](https://www.esri.com/en-us/legal/terms/full-master-agreement); production deployments should set `ARCGIS_API_KEY`. The image always shows the required attribution ("Source: Esri, Vantor, Earthstar Geographics, and the GIS User Community" and "Powered by Esri").
- **OpenStreetMap** — tiles from `tile.openstreetmap.org` follow the [OSM Tile Usage Policy](https://operations.osmfoundation.org/policies/tiles/) (light use, identifying User-Agent, respect the HTTP caching headers, no bulk downloads) and carry the "© OpenStreetMap contributors" attribution. Pasto10 is designed for light use only (one tile mosaic per registration) and keeps no local tile cache; for heavier use, switch to a commercial OSM tile provider.

### Geospatial file intake

Boundaries attached as shapefile `.zip`/`.rar`, KMZ, KML or GeoJSON are converted by Semente's `geo` extra and registered as one rural property (multi-polygon files are united). The limits are environment variables (see `.env.example`):

- `PASTO10_MAX_GEOFILE_MB` — maximum upload size in MB (default 25).
- `PASTO10_MAX_GEOFILE_VERTICES` — vertex limit of the converted geometry (default 200,000).
- `PASTO10_MAX_GEOFILE_REPAIR_VERTICES` — total budget for repairing invalid parts (default 200,000).
- `PASTO10_GEOFILE_TIMEOUT` — seconds the guarded child process may run (default 15).

A GeoJSON pasted in the chat keeps the stricter pasted-input limits (`PASTO10_MAX_POLYGON_VERTICES`, `PASTO10_MAX_POLYGON_HA`). `.rar` needs an extractor in `PATH` (`unrar`, `unar` or `bsdtar`); the Dockerfiles install `libarchive-tools`. The uploader is part of Pasto10's entrypoint (`app/streamlit_app.py`): `semente launch streamlit` runs the generic Semente UI, whose uploader does not accept geofiles.

### Language of the assistant

The assistant answers in the language the user writes in (English by default), with a decimal point and ISO dates; every prompt and tool text is English. Semente's persona default used to be Portuguese, which made the assistant answer in Portuguese, so `domain/agent.py` renders the persona itself in English (`persona_template` in `agents.yml`) and every state ends with an explicit language rule. `tests/test_language.py` checks that the prompt files contain no Portuguese.

## Acknowledgments

Pasto10 is developed by [LAPIG/UFG](https://lapig.iesa.ufg.br/) in the context of the Global Pasture Watch and Time2Graze initiatives. We thank the partners of both initiatives for producing and maintaining the map products that make this assistant possible.

## License

This project is licensed under the [GPL-3.0-or-later](LICENSE). As a Semente derivative, it must remain open.