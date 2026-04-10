#### CAFE Tutorial: Download and process NDVI
# Step 2: Calculate summer average and aggregate

#Author: Jinjie Liu
#Date: 2/22/2026


# Load packages
import os
import re
import math
import numpy as np
import xarray as xr
import rioxarray as rxr
import rasterio
import geopandas as gpd
from datetime import datetime, timedelta
from osgeo import gdal
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
import sys
sys.excepthook = sys.__excepthook__


########################### Utility Functions ###################################
# Function to convert bitstring to integer
def bitstrings_to_ints(bitstring_list):
    return [int(b, 2) for b in bitstring_list]

# Create a mask based on QA bits
def modis_mask(qc_layer, n_bits, qa_bits_from, qa_bits_to, qa_bits_reject):
    """
    qc_layer: xarray.DataArray of quality band
    n_bits: total number of bits (16 for MOD13)
    qa_bits_from, qa_bits_to: arrays of start and end bits (1-based)
    qa_bits_reject: list of strings of rejected bit combinations (comma-separated)
    """
    mask = np.zeros_like(qc_layer, dtype=bool)

    for start, end, reject_vals in zip(qa_bits_from, qa_bits_to, qa_bits_reject):
        n = end - start + 1  # number of bits
        # Shift and mask to get relevant bits
        bits_mask = (qc_layer.values.astype(np.uint16) >> (n_bits - end)) & ((1 << n) - 1)
        # Convert reject strings to integers
        reject_ints = bitstrings_to_ints(reject_vals.split(","))
        # Mask pixels that match reject values
        mask |= np.isin(bits_mask, reject_ints)
    return mask

########################### Read in Data ###################################
# Set directory
datadir = ".data" #Fill in with your directory
suffolk_dir = os.path.join(datadir, "Suffolk")

# List files (Aqua has much more data)
aqua_data_files = sorted([
    f for f in os.listdir(suffolk_dir)
    if re.match(r"MYD13.*\.hdf$", f)
])

# Data are available in 16 day increments. Summer is most of interest. 
# Adjust dates for your time period. 
# If you are working with a period of multiple years, that includes a leap year,
# you may need to repeat this process for that year specifically, as summer
# will be a different date range.
d1 = datetime.strptime("2020-06-01", "%Y-%m-%d")
d1 = int(d1.strftime("%j"))
d2 = datetime.strptime("2020-08-31", "%Y-%m-%d")
d2 = int(d2.strftime("%j"))

# Identify summer 2020 files (Julian day filtering)
# Julian day range for June 1 to Aug 31, 2020
summer_days = set(range(d1, d2+1))

# MYD13 date is characters 14 to 16 in filename (R is 1-based; Python is 0-based)
aqua_summer_2020 = [
    f for f in aqua_data_files
    if int(f[13:16]) in summer_days
]

# Read in data
hdf_files = [os.path.join(suffolk_dir, f) for f in aqua_summer_2020]

nlayers_per_snap = 12

datasets = []
counter = 0
for f in hdf_files:
    ds = gdal.Open(f)
    subdatasets = ds.GetSubDatasets()

    snap_layers = []
    for i, (name, desc) in enumerate(subdatasets):
        # Explore the different layers in the raster. 
        # We can see that layers 1 and 2 are the NDVI and EVI values, and 
        # layer 3 contains the vegetation index "quality" layer.
        print(desc)
        j = counter * nlayers_per_snap + i
        out_tif = r".data\Suffolk\{}.tif".format(j)
        gdal.Translate(
        out_tif,
        name,
        format="GTiff"
        )

        # Open as xarray DataArray
        da = rxr.open_rasterio(out_tif, masked=True)
        snap_layers.append(da)
        da.close()

    # Stack into single snapshot
    snap = xr.concat(snap_layers, dim="band")
    datasets.append(snap)
    counter = counter + 1

data_summer_2020 = xr.concat(datasets, dim="band")

########################### Quality control ###################################
# For each tile (16-day snapshot), we need to mask areas that do not have
# sufficient pixel quality. For this step, we will break up our raster layers by
# time point and then mask the NDVI and EVI layers using the VI quality layer. 
nsnaps = data_summer_2020.sizes["band"] // nlayers_per_snap
if nsnaps != math.floor(nsnaps):
   print("Unexpected number of layers / snapshot size")

# The links below have more information about the different layers. 
# The VI quality layer has a binary value with several binary bits - each bit
# represents a different quality metric. 

# Bits 1-2: Overall quality. Keep 00 (good) and maybe 01 (check other QA)
# Bits 3-6 (usefulness): Has scale of quality.
# Bits 7-8: Aerosol Quantity (climatology, low, intermediate, high)
# Bit 9: Adjacent clouds detected
# Bit 10: Atmosphere BRDF correction
# Bit 11: Mixed clouds
# Bits 12-14: Land/Water mask (ocean, land, coastline, shallow inland water, 
# ephemeral water, deep inland water, continental ocean, deep ocean). Probably want to 
# keep land 01 and 101 coastline.
# Bit 15: possible snow/ice (hopefully not relevant for summer)
# Bit 16: possible shadow

#https://www.ctahr.hawaii.edu/grem/mod13ug/sect0005.html 
#https://lpdaac.usgs.gov/documents/621/MOD13_User_Guide_V61.pdf
# Page 18 has the description of QA data set.

# What we will do is make a matrix of certain bit ranges and values for those
# ranges that we want to mask out. Then we can use the modis_mask function 
# which takes the VI quality layer and this matrix as an input to mask the 
# NDVI and EVI layers. 

# Define QA bits
from_bits = np.array([1, 9, 11, 12, 16])
to_bits   = np.array([2, 9, 11, 14, 16])
reject    = ["01,10,11", "1", "1", "000,011,100,101,110,111", "1"]

for i in range(nsnaps):
    start = i * nlayers_per_snap
    end = start + nlayers_per_snap

    r_snap = data_summer_2020.isel(band=slice(start, end))

    print(f"Processing snapshot {i+1}")

    # VI Quality band (typically band index 2)
    qc = r_snap.isel(band=2)
    plt.figure()
    qc.plot()
    plt.title(f"Quality snapshot {i+1}")
    plt.show()
    
    # Apply the mask (16-bit QA)
    quality_mask = modis_mask(qc, 16, from_bits, to_bits, reject)

    # Define custom colormap: 0 = white, 1 = yellow
    cmap = ListedColormap(["white", "yellow"])

    quality_mask_da = xr.DataArray(
    quality_mask,
    coords=qc.coords,
    dims=qc.dims
    )

    # Plot mask
    data = ~quality_mask_da
    plt.imshow(data, cmap=cmap,
           extent=[data['x'].min(), data['x'].max(),
                   data['y'].min(), data['y'].max()],
           origin='upper',  # optional, to match R's top-left origin
           aspect='equal')  # preserves correct x:y ratio

    # Legend: black = 1
    legend_elements = [
        Patch(facecolor="yellow", edgecolor="yellow", label="1")
    ]

    plt.legend(handles=legend_elements,
           loc="best",
           frameon=True)

    plt.title(f"Quality mask snapshot {i+1}")
    plt.show()

    # Choose which bands to mask: NDVI and EVI are the first two
    ndvi_evi = r_snap.isel(band=[0,1])
    # If modis_mask returns TRUE for good pixels (keep), use directly.
    # If it marks bad pixels as TRUE, uncomment the invert line below:
    # quality_mask <- !quality_mask
  
    # Apply mask (mask will set values to NA where quality_mask is NA/0)
    masked = ndvi_evi.where(~quality_mask)

    # write snapshot out as GeoTIFF (one file per snapshot)
    out_fname = os.path.join(
        suffolk_dir,
        f"summer_snapshot_{i+1}_masked.tif"
    )

    masked.rio.to_raster(out_fname)
    print("Wrote:", out_fname)

####################### Processing to Season ###################################
# List masked snapshot files
data_masked_dir = os.path.join(datadir, "Suffolk")
data_masked_files = [f for f in os.listdir(data_masked_dir) if f.startswith("summer_snapshot")]

# Open all layers as xarray DataArray
masked_layers = []
for f in data_masked_files:
    da = rxr.open_rasterio(os.path.join(data_masked_dir, f), masked=True)
    masked_layers.append(da)

# Add time to data. We need the original file names for this since they have
# the date in them.
time_vals = []

for f in aqua_summer_2020:
  year = int(f[9:13])
  jday = int(f[13:16])
  date = np.datetime64(f"{year}-01-01") + np.timedelta64(jday-1, "D")
  time_vals.append(date)

# Stack together and assign a new time dimension
data_masked = xr.concat(masked_layers, dim="time")
data_masked = data_masked.assign_coords(time=("time", time_vals))

# Select NDVI and EVI layers only
#ndvi_summer_2020 = data_masked.isel(band=0)
#evi_summer_2020 = data_masked.isel(band=1)

ndvi_summer_2020 = data_masked.isel(band=0) * 10000
evi_summer_2020  = data_masked.isel(band=1) * 10000

# Read Suffolk County shapefile
# Bring in data for Suffolk County in Massachusetts again.
# This time we will use it to crop our data down to Suffolk County. Right now we 
# have data for the tile(s) that intersect with our area of interest, so we can use
# the outline of the county to remove the excess pixels in the raster layers.
# Shapefiles for USA geometries can be found at: 
# https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html
destination_dir = "D:\\CAFE_DATA_MANAGEMENT\\NDVI\\census_data\\"  # Specify where you want to save the extracted shapefiles
ma_county = gpd.read_file(os.path.join(destination_dir, "tl_2020_us_county.shp"))
# Suffolk County, MA
ma_county_suff = ma_county.loc[ma_county["GEOID"] == "25025"]

# Reproject shapefile to raster CRS
crs_raster = data_masked.rio.crs
ma_suffolk_proj = ma_county_suff.to_crs(crs_raster)

# Crop NDVI/EVI to Suffolk County
minx, miny, maxx, maxy = ma_suffolk_proj.total_bounds

print("Extent:", minx, miny, maxx, maxy)

suff_ndvi_summer_2020 = ndvi_summer_2020.rio.clip_box(
    minx=minx,
    miny=miny,
    maxx=maxx,
    maxy=maxy
)

suff_evi_summer_2020 = evi_summer_2020.rio.clip_box(
    minx=minx,
    miny=miny,
    maxx=maxx,
    maxy=maxy
)

#suff_ndvi_summer_2020 = ndvi_summer_2020.rio.clip(ma_county_suff_proj.geometry, ma_county_suff_proj.crs, drop=True)
#suff_evi_summer_2020 = evi_summer_2020.rio.clip(ma_county_suff_proj.geometry, ma_county_suff_proj.crs, drop=True)

# Plot this new Suffolk county only layer.
# We should now see that we no longer see the entire tile, just Suffolk County.
plt.figure()
suff_ndvi_summer_2020.isel(time=0).plot(cmap="viridis")
plt.show()

# Calculate mean across time (summer average)
suff_ndvi_avgsummer_20 = suff_ndvi_summer_2020.mean(dim="time", skipna=True)
suff_evi_avgsummer_20 = suff_evi_summer_2020.mean(dim="time", skipna=True)

plt.figure()
suff_ndvi_avgsummer_20.plot(cmap="viridis")
plt.show()

plt.figure()
suff_evi_avgsummer_20.plot(cmap="viridis")
plt.show()

# Write to GeoTIFF
out_ndvi = os.path.join(datadir, "Suffolk", "summer_mean", "suffolk_2020_mean_ndvi.tif")
out_evi = os.path.join(datadir, "Suffolk", "summer_mean", "suffolk_2020_mean_evi.tif")

suff_ndvi_avgsummer_20.rio.to_raster(out_ndvi)
suff_evi_avgsummer_20.rio.to_raster(out_evi)

