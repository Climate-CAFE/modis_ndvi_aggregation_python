#### CAFE Tutorial: Download and process NDVI

#Author: Jinjie Liu
#Date: 1/27/2026

# Load packages
#
import os
from pathlib import Path
import requests
import zipfile
import earthaccess
import geopandas as gpd
import rasterio
from rasterio.plot import show
import matplotlib.pyplot as plt
import io
from osgeo import gdal
#install gdal for Python: 
#(1) Find the version you need here: https://github.com/cgohlke/geospatial-wheels/releases/tag/v2025.10.25
#(2) After downloading, install it using pip install path_to_wheel
import numpy as np

########################### Step 1: Download MODIS data from NASA EarthData ##############################

############ Utility functions ###########

# Function to download and extract shapefile
def download_and_extract_census_data(url, destination_dir):
    """Downloads a zip file from a URL and extracts its contents.

    Args:
        url: The URL of the zip file.
        destination_dir: The directory to extract the files into.
    """
    try:
        response = requests.get(url, stream=True)  # Use stream=True for large files
        response.raise_for_status()  # Raise an exception for bad status codes

        with zipfile.ZipFile(io.BytesIO(response.content)) as zip_ref:
            zip_ref.extractall(destination_dir)

    except requests.exceptions.RequestException as e:
        print(f"Error downloading file: {e}")
    except zipfile.BadZipFile:
        print("Error: Downloaded file is not a valid zip file")

def mask_fill_values(band):
    band = band.astype("float32")
    band[band <= -3000] = np.nan
    band[band >= 65535] = np.nan
    return band

def terra_lin_stretch(band):
    band = mask_fill_values(band)
    vmin = np.nanmin(band)
    vmax = np.nanmax(band)
    return np.clip((band - vmin) / (vmax - vmin), 0, 1)

def terra_like_stretch(band, q=(2, 98)):
    band = mask_fill_values(band)
    lo, hi = np.nanpercentile(band, q)
    return np.clip((band - lo) / (hi - lo), 0, 1)

def find_subdataset(name):
    for sds, desc in ds.GetSubDatasets():
        if name in desc:
            return sds
    raise ValueError(f"{name} not found")

############ Download and extract shapefile ###########

destination_dir = "D:\\CAFE_DATA_MANAGEMENT\\NDVI\\census_data\\"  # Specify where you want to save the extracted shapefiles
#destination_dir = "YOUR LOCAL PATH"

# Download and extract shapefile
download_url = "https://www2.census.gov/geo/tiger/TIGER2020/COUNTY/tl_2020_us_county.zip"  # Replace with the actual URL
download_and_extract_census_data(download_url, destination_dir)

############ Set up ###########
# Set directory to save the downloaded NASA earthdata
#
datadir = Path(".data")
(datadir / "Suffolk").mkdir(parents=True, exist_ok=True)

# Find Earthdata set 
# https://www.earthdata.nasa.gov/data/catalog/lpcloud-mod13q1-061#toc-file-naming-convention
product_aqua = "MYD13Q1"   # MODIS Aqua 16-day, 250 m; NDVI/EVI

# Set time frame
#
start = "2020-07-01"
end   = "2020-07-31"

# Bring in data for Suffolk County in Massachusetts. 
# Shapefiles for USA geometries can be found at: 
# https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html
#
ma_county = gpd.read_file(os.path.join(destination_dir, "tl_2020_us_county.shp"))
# Suffolk County, MA
ma_county_suff = ma_county.loc[ma_county["GEOID"] == "25025"]

# earthaccess uses bounding boxes
minx, miny, maxx, maxy = ma_county_suff.total_bounds

# Login to NASA Earthdata
# https://earthaccess.readthedocs.io/en/latest/user_guide/authenticate/

auth = earthaccess.login(persist=True)

############ Search and download Earthdata ###########

results = earthaccess.search_data(
    short_name=product_aqua,
    temporal=(start, end),
    bounding_box= (minx, miny, maxx, maxy)
)

files = earthaccess.download(
    results,
    local_path=datadir / "Suffolk"
)

############ Bring in raster and plot it ###########

# Tranlate HDF4 to GeoTIFF
#
hdf_file = r".data\Suffolk\MYD13Q1.A2020169.h12v04.061.2020340091454.hdf"

ds = gdal.Open(hdf_file)

for name, desc in ds.GetSubDatasets():
    print(desc)

ndvi_subdataset = find_subdataset("NDVI")
print(ndvi_subdataset)

ndvi_out_tif = r".data\Suffolk\NDVI.tif"

gdal.Translate(
    ndvi_out_tif,
    ndvi_subdataset,
    format="GTiff"
)

redFlect_subdataset = find_subdataset("red reflectance")
print(redFlect_subdataset)

redFlect_out_tif = r".data\Suffolk\REDFLECT.tif"

gdal.Translate(
    redFlect_out_tif,
    redFlect_subdataset,
    format="GTiff"
)

vi_subdataset = find_subdataset("VI Quality")
print(vi_subdataset)

vi_out_tif = r".data\Suffolk\VI.tif"

gdal.Translate(
    vi_out_tif,
    vi_subdataset,
    format="GTiff"
)

# Bring in raster
#
with rasterio.open(ndvi_out_tif) as src:
    red = src.read(1)
    crs = src.crs
    transform = src.transform

with rasterio.open(redFlect_out_tif) as src:
    green = src.read(1)
    crs = src.crs
    transform = src.transform

with rasterio.open(vi_out_tif) as src:
    blue = src.read(1)
    crs = src.crs
    transform = src.transform

# Plot it
#
r = terra_lin_stretch(red)
g = terra_lin_stretch(green)
b = terra_lin_stretch(blue)

rgb = np.dstack((r, g, b))

plt.imshow(rgb)
plt.axis("off")
plt.show()

r = terra_like_stretch(red)       # NDVI
g = terra_like_stretch(green)     # red reflectance
b = terra_like_stretch(blue)      # VI Quality (still ugly, but comparable)

rgb = np.dstack((r, g, b))
plt.imshow(rgb)
plt.axis("off")
plt.show()




