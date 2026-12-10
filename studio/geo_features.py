"""Vectorized Earth-distance features for paired geographic observations."""

import numpy as np


EARTH_RADIUS_KM = 6371.0088


def coordinate_pair_features(origin_lat, origin_lon, destination_lat, destination_lon):
    """Return great-circle and orthogonal component distances in kilometers."""
    origin_lat, origin_lon, destination_lat, destination_lon = np.broadcast_arrays(*(
        np.asarray(values, dtype=np.float64)
        for values in (origin_lat, origin_lon, destination_lat, destination_lon)
    ))
    valid = ((np.abs(origin_lat) <= 90) & (np.abs(destination_lat) <= 90)
             & (np.abs(origin_lon) <= 180) & (np.abs(destination_lon) <= 180))
    lat1, lon1, lat2, lon2 = np.radians([
        np.where(valid, values, np.nan)
        for values in (origin_lat, origin_lon, destination_lat, destination_lon)
    ])
    delta_lat = lat2 - lat1
    delta_lon = (lon2 - lon1 + np.pi) % (2 * np.pi) - np.pi
    a = np.sin(delta_lat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
    return {
        "great_circle_km": 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1))),
        "north_south_km": EARTH_RADIUS_KM * np.abs(delta_lat),
        "east_west_km": EARTH_RADIUS_KM * np.abs(delta_lon) * np.cos((lat1 + lat2) / 2),
    }


def paired_location_frame(coordinates, local_time, *, zero_is_missing=False):
    """Build tree-ready location and time features from ordered lat/lon pairs."""
    import pandas as pd

    coordinates = coordinates.copy()
    names = list(coordinates.columns)
    if len(names) != 4 or not coordinates.index.equals(local_time.index):
        raise ValueError("Expected four coordinate columns and aligned local timestamps")
    for lat, lon in zip(names[::2], names[1::2]):
        valid = coordinates[lat].abs().le(90) & coordinates[lon].abs().le(180)
        if zero_is_missing:
            valid &= coordinates[lat].ne(0) | coordinates[lon].ne(0)
        coordinates.loc[~valid, [lat, lon]] = np.nan
    base = coordinates.assign(
        year=local_time.dt.year, month=local_time.dt.month, weekday=local_time.dt.dayofweek,
        hour=local_time.dt.hour, minute=local_time.dt.minute,
    ).astype("float32")
    distances = pd.DataFrame(coordinate_pair_features(*(coordinates[name] for name in names)),
                             index=base.index, dtype="float32")
    distances["orthogonal_km"] = distances.north_south_km + distances.east_west_km
    return pd.concat([base, distances], axis=1), list(base.columns)
