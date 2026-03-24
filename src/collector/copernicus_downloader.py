"""
Copernicus Sentinel-1 SAR Data Downloader
Downloads free SAR imagery from ESA Copernicus Data Space.

Setup:
1. Register at https://dataspace.copernicus.eu
2. Set COPERNICUS_USER and COPERNICUS_PASSWORD in .env
"""

import os
import json
from datetime import datetime, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

# Predefined areas of interest for Gulf region
GULF_AOIS = {
    "uae_east": {
        "name": "UAE Eastern Border",
        "bbox": [55.5, 24.0, 56.5, 25.0],  # [west, south, east, north]
    },
    "yemen_marib": {
        "name": "Yemen Marib Region",
        "bbox": [45.0, 15.0, 46.0, 16.0],
    },
    "saudi_border": {
        "name": "Saudi-Yemen Border",
        "bbox": [43.5, 16.5, 45.0, 17.5],
    },
    "aden_port": {
        "name": "Aden Port Area",
        "bbox": [44.5, 12.5, 45.5, 13.2],
    },
    "hormuz_strait": {
        "name": "Strait of Hormuz",
        "bbox": [55.5, 26.0, 57.0, 27.0],
    },
    "red_sea_south": {
        "name": "Southern Red Sea / Bab el-Mandeb",
        "bbox": [42.5, 12.0, 44.0, 13.5],
    },
}


class CopernicusDownloader:
    """Downloads Sentinel-1 SAR data from Copernicus Data Space."""

    TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    SEARCH_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
    DOWNLOAD_URL = "https://zipper.dataspace.copernicus.eu/odata/v1/Products"

    def __init__(self):
        self.username = os.getenv("COPERNICUS_USER")
        self.password = os.getenv("COPERNICUS_PASSWORD")
        self.output_dir = Path("data/satellite/sentinel1")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.token = None

    def authenticate(self):
        """Get access token from Copernicus."""
        if not self.username or not self.password:
            raise ValueError(
                "Set COPERNICUS_USER and COPERNICUS_PASSWORD in .env\n"
                "Register at https://dataspace.copernicus.eu"
            )

        response = requests.post(
            self.TOKEN_URL,
            data={
                "client_id": "cdse-public",
                "username": self.username,
                "password": self.password,
                "grant_type": "password",
            },
            timeout=30,
        )
        response.raise_for_status()
        self.token = response.json()["access_token"]
        logger.info("Authenticated with Copernicus Data Space")

    def search_products(self, bbox, start_date, end_date, max_results=10):
        """Search for Sentinel-1 GRD products in area of interest.

        Args:
            bbox: [west, south, east, north] in degrees
            start_date: Start date string "YYYY-MM-DD"
            end_date: End date string "YYYY-MM-DD"
            max_results: Maximum number of products to return
        """
        west, south, east, north = bbox
        polygon = f"POLYGON(({west} {south},{east} {south},{east} {north},{west} {north},{west} {south}))"

        filter_query = (
            f"Collection/Name eq 'SENTINEL-1' "
            f"and Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' "
            f"and att/OData.CSC.StringAttribute/Value eq 'GRD') "
            f"and OData.CSC.Intersects(area=geography'SRID=4326;{polygon}') "
            f"and ContentDate/Start gt {start_date}T00:00:00.000Z "
            f"and ContentDate/Start lt {end_date}T23:59:59.999Z"
        )

        response = requests.get(
            self.SEARCH_URL,
            params={
                "$filter": filter_query,
                "$orderby": "ContentDate/Start desc",
                "$top": max_results,
            },
            timeout=30,
        )
        response.raise_for_status()
        products = response.json().get("value", [])

        logger.info(f"Found {len(products)} Sentinel-1 products")
        for p in products:
            logger.info(f"  {p['Name']} | {p['ContentDate']['Start'][:10]} | {p['ContentLength']/(1024*1024):.0f}MB")

        return products

    def download_product(self, product_id, product_name):
        """Download a single product."""
        if not self.token:
            self.authenticate()

        output_path = self.output_dir / f"{product_name}.zip"
        if output_path.exists():
            logger.info(f"Already downloaded: {product_name}")
            return output_path

        url = f"{self.DOWNLOAD_URL}({product_id})/$value"
        headers = {"Authorization": f"Bearer {self.token}"}

        logger.info(f"Downloading {product_name}...")
        response = requests.get(url, headers=headers, stream=True, timeout=300)
        response.raise_for_status()

        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0

        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded / total * 100
                    if downloaded % (50 * 8192) == 0:
                        logger.info(f"  {pct:.0f}% ({downloaded/(1024*1024):.0f}MB)")

        logger.info(f"Downloaded: {output_path} ({downloaded/(1024*1024):.0f}MB)")
        return output_path

    def download_pair(self, aoi_key, days_apart=30, reference_date=None):
        """Download a before/after pair for change detection.

        Args:
            aoi_key: Key from GULF_AOIS dict
            days_apart: Days between before and after images
            reference_date: "YYYY-MM-DD" for the 'after' image (default: today)
        """
        if aoi_key not in GULF_AOIS:
            logger.error(f"Unknown AOI: {aoi_key}. Available: {list(GULF_AOIS.keys())}")
            return None, None

        aoi = GULF_AOIS[aoi_key]
        bbox = aoi["bbox"]

        if reference_date is None:
            ref = datetime.now()
        else:
            ref = datetime.strptime(reference_date, "%Y-%m-%d")

        # Search for "after" image (near reference date)
        after_start = (ref - timedelta(days=15)).strftime("%Y-%m-%d")
        after_end = ref.strftime("%Y-%m-%d")

        # Search for "before" image
        before_ref = ref - timedelta(days=days_apart)
        before_start = (before_ref - timedelta(days=15)).strftime("%Y-%m-%d")
        before_end = before_ref.strftime("%Y-%m-%d")

        logger.info(f"Searching for pair over {aoi['name']}...")
        logger.info(f"  Before window: {before_start} to {before_end}")
        logger.info(f"  After window:  {after_start} to {after_end}")

        after_products = self.search_products(bbox, after_start, after_end, max_results=1)
        before_products = self.search_products(bbox, before_start, before_end, max_results=1)

        if not after_products or not before_products:
            logger.warning("Could not find matching pair. Try different dates.")
            return None, None

        # Download both
        self.authenticate()
        before_path = self.download_product(
            before_products[0]["Id"], before_products[0]["Name"]
        )
        after_path = self.download_product(
            after_products[0]["Id"], after_products[0]["Name"]
        )

        # Save metadata
        meta = {
            "aoi": aoi,
            "before": {
                "name": before_products[0]["Name"],
                "date": before_products[0]["ContentDate"]["Start"],
                "path": str(before_path),
            },
            "after": {
                "name": after_products[0]["Name"],
                "date": after_products[0]["ContentDate"]["Start"],
                "path": str(after_path),
            },
        }
        meta_path = self.output_dir / f"pair_{aoi_key}_{ref.strftime('%Y%m%d')}.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        logger.info(f"Pair metadata saved to {meta_path}")
        return before_path, after_path

    def list_available_aois(self):
        """Print available areas of interest."""
        print("\nAvailable Areas of Interest:")
        print("-" * 50)
        for key, aoi in GULF_AOIS.items():
            bbox = aoi["bbox"]
            print(f"  {key:20s} | {aoi['name']}")
            print(f"  {'':20s} | bbox: {bbox}")
        print()


def main():
    """Example: search for SAR data over UAE."""
    downloader = CopernicusDownloader()
    downloader.list_available_aois()

    # Search only (no download) — works without credentials
    print("\nSearching for recent Sentinel-1 data over UAE Eastern Border...")
    try:
        products = downloader.search_products(
            bbox=GULF_AOIS["uae_east"]["bbox"],
            start_date="2026-02-01",
            end_date="2026-03-24",
            max_results=5,
        )
        if products:
            print(f"\nFound {len(products)} products. To download, set credentials in .env")
    except Exception as e:
        print(f"\nSearch requires internet. Error: {e}")
        print("To download data:")
        print("  1. Register at https://dataspace.copernicus.eu")
        print("  2. Set COPERNICUS_USER and COPERNICUS_PASSWORD in .env")
        print("  3. Run: python -m src.collector.copernicus_downloader")


if __name__ == "__main__":
    main()
