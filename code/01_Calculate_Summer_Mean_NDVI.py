#### CAFE Tutorial: Download and process NDVI
# Step 2: Calculate summer average

# Author: Jinjie Liu


# Load packages
import os
import re
import math
import numpy as np
import pandas as pd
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
inputdir = os.path.join(datadir, "modis_layers")

# List files (Aqua has much more data)
aqua_summer = sorted([
    f for f in os.listdir(inputdir)
    if re.match(r"MYD13.*\.hdf$", f)
])

# Read in data
hdf_files = [os.path.join(inputdir, f) for f in aqua_summer]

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
        out_tif = r".data\modis_layers\{}.tif".format(j)
        gdal.Translate(
        out_tif,
        name,
        format="GTiff"
        )

        # Open as xarray DataArray
        da = rxr.open_rasterio(out_tif, masked=True, chunks={"x": 1000, "y": 1000})
        da = da.squeeze()
        snap_layers.append(da)
        da.close()

    # Stack into single snapshot
    snap = xr.concat(snap_layers, dim="layer")
    datasets.append(snap)
    counter = counter + 1

data_summer = xr.concat(datasets, dim="time", join="override", compat="override", coords="minimal")
layer_names = [
    "250m 16 days NDVI",
    "250m 16 days EVI",
    "250m 16 days VI Quality",
    "250m 16 days red reflectance",
    "250m 16 days NIR reflectance",
    "250m 16 days blue reflectance",
    "250m 16 days MIR reflectance",
    "250m 16 days view zenith angle",
    "250m 16 days sun zenith angle",
    "250m 16 days relative azimuth angle",
    "250m 16 days composite day of the year",
    "250m 16 days pixel reliability"
]

data_summer = data_summer.assign_coords(
    layer=layer_names
)
########################### Quality control ###################################
interdir = os.path.join(datadir, "masked")
os.makedirs(interdir, exist_ok=True)

# For each tile (16-day snapshot), we need to mask areas that do not have
# sufficient pixel quality. For this step, we will break up our raster layers by
# time point and then mask the NDVI and EVI layers using the VI quality layer. 
nsnaps = data_summer.sizes["time"]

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
    print(f"Processing snapshot {i+1}")

    r_snap = data_summer.isel(time=i)

    # Find QA layer (VI Quality)
    qc = r_snap.sel(layer="250m 16 days VI Quality")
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

    # Legend
    legend_elements = [
        Patch(facecolor="yellow", edgecolor="yellow", label="1")
    ]

    plt.legend(handles=legend_elements,
           loc="best",
           frameon=True)

    plt.title(f"Quality mask snapshot {i+1}")
    plt.show()

    # Choose which bands to mask: NDVI and EVI are the first two
    ndvi_evi = r_snap.sel(layer=[
            "250m 16 days NDVI",
            "250m 16 days EVI"
        ])

    # If modis_mask returns TRUE for good pixels (keep), use directly.
    # If it marks bad pixels as TRUE, uncomment the invert line below:
    # quality_mask <- !quality_mask
  
    # Apply mask (mask will set values to NA where quality_mask is NA/0)
    masked = ndvi_evi.where(~quality_mask)

    # write snapshot out as GeoTIFF (one file per snapshot)
    out_fname = os.path.join(
        interdir,
        f"summer_snapshot_{i+1}_masked.tif"
    )

    masked.rio.to_raster(out_fname)
    print("Wrote:", out_fname)

####################### Processing to Season ###################################
# List masked snapshot files
data_masked_dir = os.path.join(datadir, "masked")
data_masked_files = [f for f in os.listdir(data_masked_dir) if f.startswith("summer_snapshot")]

# Open all layers as xarray DataArray
masked_layers = []
for f in data_masked_files:
    da = rxr.open_rasterio(os.path.join(data_masked_dir, f), masked=True)
    masked_layers.append(da)

# Stack along time dimension
data_masked = xr.concat(
    masked_layers,
    dim="time"
    #join="override",
    #compat="override",
    #coords="minimal"
)

print(data_masked.coords["band"].values)

# Rename band dimension to layer
data_masked = data_masked.rename({"band": "layer"})

# Assign names
data_masked = data_masked.assign_coords(
    layer=[
        "250m 16 days NDVI",
        "250m 16 days EVI"
    ]
)

print(data_masked.layer.values)

# Add time to data. We need the original file names for this since they have
# the date in them.
# Extract YYYYJJJ
yjjj_all = [
    os.path.basename(f).split(".")[1][1:]
    for f in hdf_files
]

print(yjjj_all)

# Unique dates
yjjj_unique = np.unique(yjjj_all)

# Convert YYYYJJJ -> DATETIME
dates_unique = pd.to_datetime(
    yjjj_unique,
    format="%Y%j"
)

print(dates_unique)

# Assign the date
data_masked = data_masked.assign_coords(
    time=dates_unique
)

print(data_masked.time.values)

# Get NDVI and EVI only
ndvi_summer = data_masked.sel(
    layer="250m 16 days NDVI"
)

evi_summer = data_masked.sel(
    layer="250m 16 days EVI"
)

# Create unique layer names with dates
ndvi_names = [
    f"250m_16_days_NDVI_{d.strftime('%Y%m%d')}"
    for d in dates_unique
]

evi_names = [
    f"250m_16_days_EVI_{d.strftime('%Y%m%d')}"
    for d in dates_unique
]

print(ndvi_names)
print(evi_names)

# Assign names as coordinates
ndvi_summer = ndvi_summer.assign_coords(
    time_name=("time", ndvi_names)
)

evi_summer = evi_summer.assign_coords(
    time_name=("time", evi_names)
)

print(ndvi_summer.time_name.values)
print(evi_summer.time_name.values)

# Bring in your administrative boundaries again.
# Example: Suffolk County in Massachusetts.
# This time we will use it to crop our data down to Suffolk County. Right now we 
# have data for the tile(s) that intersect with our area of interest, so we can use
# the outline of the county to remove the excess pixels in the raster layers.
# Shapefiles for USA geometries can be found at: 
# https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html
destination_dir = "D:\\CAFE_DATA_MANAGEMENT\\NDVI\\census_data\\"  # Specify where you want to save the extracted shapefiles
all_county = gpd.read_file(os.path.join(destination_dir, "tl_2020_us_county.shp"))
# Suffolk County, MA
ma_county_suff = all_county.loc[all_county["GEOID"] == "25025"]

# Reproject shapefile to raster CRS
crs_raster = data_masked.rio.crs
ma_suffolk_proj = ma_county_suff.to_crs(crs_raster)

# Crop NDVI/EVI to Suffolk County
minx, miny, maxx, maxy = ma_suffolk_proj.total_bounds

print("Extent:", minx, miny, maxx, maxy)

crop_ndvi_summer = ndvi_summer.rio.clip_box(
    minx=minx,
    miny=miny,
    maxx=maxx,
    maxy=maxy
)

crop_evi_summer = evi_summer.rio.clip_box(
    minx=minx,
    miny=miny,
    maxx=maxx,
    maxy=maxy
)

# Plot this new Suffolk county only layer.
# We should now see that we no longer see the entire tile, just Suffolk County.
plt.figure()
crop_ndvi_summer.isel(time=0).plot(cmap="viridis")
plt.title("Cropped NDVI")
plt.show()

# FUNCTION: Calculate annual summer mean
def annual_mean_by_year(rast, years):
    out_list = []

    # Convert time coordinate to pandas datetime
    dates = pd.to_datetime(rast.time.values)

    sample_name = str(rast.time_name.values[0])
    prefix = re.sub(r"_\d{8}$", "", sample_name)
    print("Prefix:", prefix)

    for yr in years:
        # Select indices for this year
        sel = dates.year == yr

        if sel.sum() == 0:
            print(f"No layers found for year {yr}")
            continue

        # Subset
        subr = rast.sel(time=sel)

        # Mean across time dimension
        yr_mean = subr.mean(dim="time", skipna=True)

        representative_time = subr.time.values[0]

        yr_mean = yr_mean.expand_dims(
            time=[representative_time]
        )

        # Add descriptive layer name
        yr_mean = yr_mean.assign_coords(
            time_name=("time", [f"{prefix}_{yr}"])
        )
        
        out_list.append(yr_mean)

    # Combine yearly means
    result = xr.concat(out_list, dim="time")

    return result

# Years of interest
years = np.arange(2020, 2023)

# Calculate annual means
crop_ndvi_avgsummer_byyear = annual_mean_by_year(
    crop_ndvi_summer,
    years
)

crop_evi_avgsummer_byyear = annual_mean_by_year(
    crop_evi_summer,
    years
)

print(crop_ndvi_avgsummer_byyear)
print(crop_evi_avgsummer_byyear)

# Plot results
for i in range(len(crop_ndvi_avgsummer_byyear.time)):
    da = crop_ndvi_avgsummer_byyear.isel(time=i)
    plt.figure(figsize=(6, 5))
    da.plot(cmap="viridis")
    plt.title(str(da.time_name.values))
    plt.show()

for i in range(len(crop_evi_avgsummer_byyear.time)):
    da = crop_evi_avgsummer_byyear.isel(time=i)
    plt.figure(figsize=(6, 5))
    da.plot(cmap="viridis")
    plt.title(str(da.time_name.values))
    plt.show()

# Write output rasters
outdir = os.path.join(datadir, "summer_mean")
os.makedirs(outdir, exist_ok=True)

# NDVI
crop_ndvi_avgsummer_byyear.rio.to_raster(
    os.path.join(outdir, "mean_summer_ndvi.tif")
)

# EVI
crop_evi_avgsummer_byyear.rio.to_raster(
    os.path.join(outdir, "mean_summer_evi.tif")
)

print("Finished writing rasters.")

