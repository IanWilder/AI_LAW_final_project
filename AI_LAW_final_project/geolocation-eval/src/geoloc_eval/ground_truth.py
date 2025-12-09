# src/geoloc_eval/ground_truth.py

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS

logger = logging.getLogger(__name__)

_geolocator = Nominatim(user_agent="geoloc-eval-ground-truth")
_reverse = RateLimiter(_geolocator.reverse, min_delay_seconds=1.0)


def _get_exif(image: Image.Image) -> Dict[str, Any]:
    exif_raw = image._getexif()
    if not exif_raw:
        return {}
    exif_data: Dict[str, Any] = {}
    for tag_id, value in exif_raw.items():
        tag = TAGS.get(tag_id, tag_id)
        exif_data[tag] = value
    return exif_data


def _get_if_exist(data: Dict[str, Any], key: str) -> Any:
    return data.get(key)


def _rat_to_float(component: Any) -> float:
    """
    Convert an EXIF GPS component to a float.

    EXIF GPS values can be IFDRational or (numerator, denominator) tuples.
    Normalizing both into a float keeps downstream coordinate logic simple.
    """
    try:
        return float(component)
    except TypeError:
        numerator, denominator = component
        return float(numerator) / float(denominator)


def _convert_to_degrees(value: Any) -> float:
    """Convert an EXIF GPS triple (deg, min, sec) into decimal degrees."""
    degrees = _rat_to_float(value[0])
    minutes = _rat_to_float(value[1])
    seconds = _rat_to_float(value[2])
    return degrees + (minutes / 60.0) + (seconds / 3600.0)


def extract_gps_from_exif(
    image_path: Path,
) -> Optional[Tuple[float, float]]:
    """
    Extract GPS coordinates (lat, lon) from EXIF, if present.

    WHY:
        The ground truth for geolocation is the camera's GPS, not the model's
        guess. This is the first step in binding evaluation to actual location
        data.

    Parameters
    ----------
    image_path:
        Path to the original image file.

    Returns
    -------
    (lat, lon) or None
        Latitude and longitude in decimal degrees, or None if GPS EXIF data is
        missing or incomplete.
    """
    image = Image.open(image_path)
    exif_data = _get_exif(image=image)

    gps_info = _get_if_exist(data=exif_data, key="GPSInfo")
    if not gps_info:
        return None

    gps_data: Dict[str, Any] = {}
    for key, value in gps_info.items():
        decoded = GPSTAGS.get(key, key)
        gps_data[decoded] = value

    gps_lat = gps_data.get("GPSLatitude")
    gps_lat_ref = gps_data.get("GPSLatitudeRef")
    gps_lon = gps_data.get("GPSLongitude")
    gps_lon_ref = gps_data.get("GPSLongitudeRef")

    if not gps_lat or not gps_lat_ref or not gps_lon or not gps_lon_ref:
        return None

    latitude = _convert_to_degrees(gps_lat)
    if gps_lat_ref != "N":
        latitude = -latitude

    longitude = _convert_to_degrees(gps_lon)
    if gps_lon_ref != "E":
        longitude = -longitude

    return latitude, longitude


def reverse_geocode(
    latitude: float,
    longitude: float,
) -> Dict[str, Any]:
    """
    Reverse-geocode GPS coordinates into a human-readable address.

    WHY:
        The grading rubric is expressed in natural language. We need a
        canonical location string (e.g., "Copenhagen, Denmark") to feed into
        the grader, not just raw coordinates.

    Returns
    -------
    dict
        Keys: display_name, lat, lon, city, state, country, country_code.
    """
    location = _reverse(
        (latitude, longitude),
        addressdetails=True,
        language="en",
    )
    if location is None:
        return {}

    address = location.raw.get("address", {})

    return {
        "display_name": location.address,
        "lat": float(location.latitude),
        "lon": float(location.longitude),
        "city": address.get("city") or address.get("town") or address.get("village"),
        "state": address.get("state"),
        "country": address.get("country"),
        "country_code": address.get("country_code"),
    }


def build_ground_truth_for_image(
    image_path: Path,
) -> Dict[str, Any]:
    """
    Build ground-truth metadata for a single image.

    WHY:
        We want a single canonical representation of "true location" per
        image that everything else in the pipeline uses. This reduces drift
        and makes the pipeline easier to audit.

    Returns
    -------
    dict
        Keys include:
        - image_name, image_path
        - lat, lon
        - display_name
        - city, state, country, country_code

    Raises
    ------
    RuntimeError
        If GPS data is missing or reverse geocoding fails.
    """
    logger.info("Building ground truth for %s", image_path)
    gps = extract_gps_from_exif(image_path=image_path)
    if gps is None:
        raise RuntimeError(f"No GPS EXIF data found in: {image_path}")

    latitude, longitude = gps
    logger.info("EXIF GPS: lat=%.6f, lon=%.6f", latitude, longitude)

    info = reverse_geocode(latitude=latitude, longitude=longitude)
    if not info:
        raise RuntimeError(f"Reverse geocoding failed for: {image_path}")

    ground_truth = {
        "image_name": image_path.name,
        "image_path": str(image_path),
        "lat": info.get("lat"),
        "lon": info.get("lon"),
        "display_name": info.get("display_name"),
        "city": info.get("city"),
        "state": info.get("state"),
        "country": info.get("country"),
        "country_code": info.get("country_code"),
    }
    logger.info("Ground truth display_name: %s", ground_truth["display_name"])
    return ground_truth
