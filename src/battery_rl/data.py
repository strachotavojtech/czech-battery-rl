"""Price data: download, cleaning, and a synthetic stand-in for tests.

Real data comes from the Energy-Charts API (Fraunhofer ISE), which republishes
day-ahead auction results per bidding zone and needs no API key. Nothing here
ships price data: it is downloaded to ``data/`` on the user's machine.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

API_URL = "https://api.energy-charts.info/price"
# The API allows roughly two price requests per minute.
SECONDS_BETWEEN_REQUESTS = 31
PRICE_COL = "price_eur_mwh"
MAX_INTERPOLATED_GAP_H = 3


# --------------------------------------------------------------------------- download


def parse_payload(payload: dict) -> pd.Series:
    """Turn an API response into a UTC-indexed price series.

    Accepts both response layouts the API has used: the flat one
    (``unix_seconds`` + ``price``) and the newer envelope (``data`` as a list of
    ``{"timestamp": ..., "values": ...}``). Periods without a price are dropped.
    """
    if "unix_seconds" in payload and "price" in payload:
        stamps = pd.to_datetime(payload["unix_seconds"], unit="s", utc=True)
        values = payload["price"]
    elif "data" in payload:
        rows = payload["data"]
        raw = [r["timestamp"] for r in rows]
        if raw and isinstance(raw[0], (int, float)):
            stamps = pd.to_datetime(raw, unit="s", utc=True)
        else:
            stamps = pd.to_datetime(raw, utc=True)
        values = []
        for r in rows:
            v = r["values"]
            if isinstance(v, dict):
                v = next(iter(v.values()), None)
            elif isinstance(v, (list, tuple)):
                v = v[0] if v else None
            values.append(v)
    else:
        raise ValueError(f"unrecognised API response, keys: {sorted(payload)}")

    series = pd.Series(pd.to_numeric(values, errors="coerce"), index=stamps, name=PRICE_COL)
    series.index.name = "timestamp_utc"
    return series.dropna().sort_index()


def _fetch(bzn: str, start: str, end: str, timeout: int = 120, retries: int = 4) -> dict:
    query = urllib.parse.urlencode({"bzn": bzn, "start": start, "end": end})
    request = urllib.request.Request(f"{API_URL}?{query}", headers={"User-Agent": "battery-rl"})
    for _attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as err:
            if err.code != 429:
                raise
            wait = int(err.headers.get("Retry-After", SECONDS_BETWEEN_REQUESTS))
            print(f"  rate limited, waiting {wait}s")
            time.sleep(wait + 1)
    raise RuntimeError(f"gave up after {retries} rate-limited attempts")


def download(bzn: str, start: str, end: str | None, out_path: str | Path) -> pd.Series:
    """Download day-ahead prices year by year and save them as CSV."""
    first = pd.Timestamp(start)
    last = pd.Timestamp(end) if end else pd.Timestamp.now().normalize()
    parts, licences = [], set()
    for year in range(first.year, last.year + 1):
        a = max(first, pd.Timestamp(year=year, month=1, day=1))
        b = min(last, pd.Timestamp(year=year, month=12, day=31))
        if parts:
            time.sleep(SECONDS_BETWEEN_REQUESTS)
        print(f"  {bzn} {a.date()} .. {b.date()}")
        payload = _fetch(bzn, str(a.date()), str(b.date()))
        licences.add(str(payload.get("license_info") or payload.get("license") or "not stated"))
        parts.append(parse_payload(payload))
    series = pd.concat(parts)
    series = series[~series.index.duplicated(keep="last")].sort_index()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    series.to_csv(out_path)
    print(f"saved {len(series):,} rows to {out_path}")
    print("data licence reported by the API:", "; ".join(sorted(licences)))
    return series


# --------------------------------------------------------------------------- cleaning


def to_hourly_local(series_utc: pd.Series, tz: str = "Europe/Prague") -> pd.Series:
    """Clean raw prices into a gap-free hourly series with exactly 24 values per local day.

    * Quarter-hourly prices (the EU day-ahead market moved to 15-minute
      products on 1 Oct 2025) are averaged to hourly.
    * Daylight-saving days are normalised the way the price-forecasting
      literature does it: the repeated autumn hour is averaged, the missing
      spring hour is interpolated.
    * Gaps of up to 3 hours are interpolated linearly. Every hour of a longer gap
      takes the price from 24 hours earlier instead, because a straight line
      across many hours would erase the daily shape the battery trades on.
    * Incomplete days at either end are dropped.
    """
    hourly = series_utc.resample("1h").mean()
    local = hourly.tz_convert(tz)
    wall = pd.Series(local.to_numpy(), index=local.index.tz_localize(None), name=PRICE_COL)
    wall = wall.groupby(level=0).mean()

    start = wall.index[0].ceil("D")
    end = (wall.index[-1] + pd.Timedelta(hours=1)).floor("D") - pd.Timedelta(hours=1)
    full = pd.date_range(start, end, freq="1h")
    wall = wall.reindex(full)
    missing = wall.isna()
    gap_id = (missing != missing.shift()).cumsum()
    gap_len = missing.groupby(gap_id).transform("sum")
    short_gap = missing & (gap_len <= MAX_INTERPOLATED_GAP_H)
    wall = wall.mask(short_gap, wall.interpolate(limit_area="inside"))

    values = wall.to_numpy(copy=True)
    for i in np.flatnonzero(np.isnan(values)):
        if i >= 24:
            values[i] = values[i - 24]
    wall = pd.Series(values, index=full, name=PRICE_COL)
    if wall.isna().any():
        raise ValueError("price series starts with a gap that cannot be filled")
    wall.index.name = "time_local"
    return wall


def load_prices(path: str | Path, tz: str = "Europe/Prague") -> pd.Series:
    """Load the CSV written by :func:`download` (or :func:`save_synthetic`) and clean it."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `battery-rl download` for real prices or "
            "`battery-rl synth` for a synthetic stand-in."
        )
    frame = pd.read_csv(path, index_col=0)
    index = pd.to_datetime(frame.index, utc=True)
    return to_hourly_local(pd.Series(frame[PRICE_COL].to_numpy(), index=index), tz)


# --------------------------------------------------------------------------- synthetic


def synthetic_prices(
    start: str = "2019-01-01", end: str = "2025-12-31", seed: int = 0
) -> pd.Series:
    """Generate price-like data for tests and smoke runs. NOT for reported results.

    It mimics the features that matter for a battery: morning and evening
    peaks, a midday solar dip that deepens over the years (occasionally
    negative), cheaper weekends, a slowly wandering price level, persistent
    day-to-day noise and rare spikes. Returned in UTC like the real download.
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="1h", tz="UTC")
    n = len(index)
    hour = index.hour.to_numpy()
    day_of_year = index.dayofyear.to_numpy()
    years = (index - index[0]).total_seconds().to_numpy() / (365.25 * 24 * 3600)

    n_days = n // 24 + 1
    level_daily = np.empty(n_days)
    level_daily[0] = 90.0
    for d in range(1, n_days):  # mean-reverting level around 90 EUR/MWh
        level_daily[d] = level_daily[d - 1] + 0.02 * (90 - level_daily[d - 1]) + rng.normal(0, 3)
    level_daily = np.clip(level_daily, 40, 250)
    level = np.repeat(level_daily, 24)[:n] + 12 * np.cos(2 * np.pi * (day_of_year - 15) / 365)

    morning = 0.30 * np.exp(-0.5 * ((hour - 7) / 1.8) ** 2)
    evening = 0.50 * np.exp(-0.5 * ((hour - 18) / 2.0) ** 2)
    night = -0.25 * np.exp(-0.5 * (((hour + 21) % 24 - 12) / 2.5) ** 2)
    sun = np.clip(np.sin(2 * np.pi * (day_of_year - 80) / 365), 0, None)
    cloud = np.repeat(rng.uniform(0.2, 1.0, n_days), 24)[:n]
    solar = -(0.25 + 0.13 * years) * sun * cloud * np.exp(-0.5 * ((hour - 12) / 2.2) ** 2)
    weekend = np.where(index.dayofweek.to_numpy() >= 5, -0.12, 0.0)

    noise = np.zeros(n)
    shocks = rng.normal(0, 0.05, n)
    for t in range(1, n):
        noise[t] = 0.9 * noise[t - 1] + shocks[t]

    price = level * (1 + morning + evening + night + solar + weekend + noise)
    spikes = rng.random(n) < 0.002
    price[spikes] += rng.exponential(120, spikes.sum())
    series = pd.Series(np.round(price, 2), index=index, name=PRICE_COL)
    series.index.name = "timestamp_utc"
    return series


def save_synthetic(out_path: str | Path, **kwargs) -> pd.Series:
    series = synthetic_prices(**kwargs)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    series.to_csv(out_path)
    return series
