# Created by: Zach Popp
# Adapted by: Jinjie Liu
# Date Created: 04/08/2025
# Version Number: v1
# Date Modified: 
# Modifications:
#   Code modified from: https://github.com/Climate-CAFE/modis5-daily-heat-aggregation-python
#
# *************************************************************** #
# ~~~~~~~  MODIS Re-Analysis Raster Aggregation Point      ~~~~~~~ #
# *************************************************************** #
#   Adapted from scripts developed by Keith Spangler, Muskaan Khemani for 
#       processing raster data onto polygon boundaries:
#       https://github.com/Climate-CAFE/population_weighting_raster_data/blob/main/Population_Weighting_Raster_to_Census_Units.R
#
# Overview:
#     Process MODIS rasters to administrative boundaries. This script is the 
#     second in a two-step raster processing process (following the steps to 
#     create mean summer NDVI and EVI in scripts 1-2). We will use the linked
#     grid cell - polygon points to extract NDVI and EVI and
#     then estimate polygon-level area weighted summer measures.
#
# Install required packages
#
import geopandas as gpd
import os 
import glob
import xarray
import rioxarray
import shapely
from shapely.validation import make_valid, explain_validity
from shapely.geometry import Polygon
import numpy as np
from osgeo import gdal, ogr
import rasterio
import pandas as pd
from functools import reduce
import re
import matplotlib.pyplot as plt
import xvec

# S2 is for computing distances, areas, etc. on a SPHERE (using
# geographic coordinates, i.e., lat/lon in decimal-degrees); no need for this
# extra computational processing time if using PROJECTED coordinates,
# since these are already mapped to a flat surface. Here, pm25
# is indeed in geographic coordinates, but the scale of areas we are 
# interested in is very small, and hence the error introduced by 
# ignoring the Earth's curvature over these tiny areas is negligible and
# a reasonable trade off given the dramatic reduction in processing time. Moreover,
# the areas we calculate are not an integral part of the process
# and any error in that step would not materially impact the final output.
# Python GeoPandas package uses Shapely under the hood, which is a library
# for manipulating and analyzing planar not spherical geometric objects.

# Check package version numbers
#
if gpd.__version__ < "1.0.1" or xarray.__version__ < "2024.9.0" \
    or rioxarray.__version__ < "0.17.0" or shapely.__version__ < "2.0.6" \
    or np.__version__ >= "2.0.0" or gdal.__version__ < "3.9.2":

    print("WARNING: packages are outdated and may result in errors.")

################### User Defined Parameters ###################################

# Set up directories to read in and output data
#
dir_path = "D:\\CAFE_DATA_MANAGEMENT\\NDVI\\PythonApplication1\\PythonApplication1\\.data\\"
modis_interdir = dir_path + "Suffolk\\summer_mean\\"
outdir = dir_path + "OutputData\\"
points_dir = dir_path + "MODIS_Fishnet\\"

################### Run Processing to Aggregate ##########################

# Set name of geographic feature across which you want to summarize. This
# should be a column in the extraction_pts datasets
#
agg_geo = "GEOID"

# Set year to process
#
years_to_agg = list(range(2020, 2021))

# Define a function to calculate sums such that if all values are NA then it returns
# NA rather than 0.
#
def sumfun(x):
	if x.isnull().all():
		return None
	else:
		return x.sum(skipna=True)


# Input GEOID
region_in = "25025"

# Read in extraction points (equivalent to vect())
#
input_path = f"{points_dir}/MODIS_county_usreg{region_in}_extraction_pts.gpkg"
extraction_pts = gpd.read_file(input_path)

# List all MODIS NDVI and EVI files
#
all_files = glob.glob(os.path.join(modis_interdir, "*.tif"))

# Filter using regex (ndvi.*.tif OR evi.*.tif)
#
modis_files = [f for f in all_files if re.search(r"(ndvi.*\.tif$|evi.*\.tif$)", f)]

ndvi_all = None
evi_all = None

for year in years_to_agg:
    print(f"Now processing {year}")

    # Subset files for this year
    #
    modis_files_yr = [f for f in modis_files if str(year) in os.path.basename(f)]

    # Separate NDVI and EVI
    #
    ndvi_file = [f for f in modis_files_yr if "ndvi" in os.path.basename(f).lower()][0]
    evi_file  = [f for f in modis_files_yr if "evi" in os.path.basename(f).lower()][0]

    # Read in NDVI and EVI
    #
    ndvi = rioxarray.open_rasterio(ndvi_file).squeeze()
    evi  = rioxarray.open_rasterio(evi_file).squeeze()

    # Rename the layers from "mean" to something more descriptive
    #
    ndvi = ndvi.rename(f"summer_mean_ndvi_{year}")
    evi  = evi.rename(f"summer_mean_evi_{year}")

    # Reproject the layers to WGS84 (EPSG:4326)
    #
    ndvi = ndvi.rio.reproject("EPSG:4326")
    evi  = evi.rio.reproject("EPSG:4326")

    # Stack along new "time" dimension
    #
    if ndvi_all is None:
        ndvi_all = ndvi.expand_dims(time=[year])
    else:
        ndvi_all = xarray.concat([ndvi_all, ndvi.expand_dims(time=[year])], dim="time")

    if evi_all is None:
        evi_all = evi.expand_dims(time=[year])
    else:
        evi_all = xarray.concat([evi_all, evi.expand_dims(time=[year])], dim="time")

    # Combine NDVI and EVI stacks
    #
    list_rasters = xarray.concat([ndvi_all, evi_all], dim="variable")
    
    # Project points to match raster CRS
    #
    extraction_pts_cut = extraction_pts.to_crs(ndvi_all.rio.crs)

    # Convert point geometries to coordinates
    #
    coords = pd.DataFrame({
        "x": extraction_pts_cut.geometry.x,
        "y": extraction_pts_cut.geometry.y
    })

    # Extract daily summaries to point-based grid
    #
    ndvi_vals = ndvi_all.xvec.extract_points(extraction_pts_cut["geometry"], 
                                        x_coords="x", 
                                        y_coords="y")
    ndvi_series = pd.Series(ndvi_vals.values.flatten(), name=ndvi_all.name)

    # Join results with extraction points (includes geographic identifiers)
    #
    ndvi_pts = extraction_pts_cut.reset_index(drop=True).join(ndvi_series)

    evi_vals = evi_all.xvec.extract_points(extraction_pts_cut["geometry"], 
                                        x_coords="x", 
                                        y_coords="y")
    evi_series = pd.Series(evi_vals.values.flatten(), name=evi_all.name)
    evi_pts = extraction_pts_cut.reset_index(drop=True).join(evi_series)

    ####################### Link Missing Data ##################################
    # Note that here were are linking points that are missing to the nearest
    # value. This may not be advisable in all contexts! Exploring where missing
    # points are is important to determine whether leaving as missing or joining
    # to nearest available points is advisable

    # Convert to GeoDataFrame (already is, but ensure structure)
    #
    ndvi_pts_gdf = gpd.GeoDataFrame(ndvi_pts, geometry="geometry", crs=extraction_pts_cut.crs)
    evi_pts_gdf  = gpd.GeoDataFrame(evi_pts, geometry="geometry", crs=extraction_pts_cut.crs)

    # Examine where NA values are - for Suffok County, they are mostly water 
    # or very close to the coastline.
    # Create NA indicator column (example assumes 2020 variable name exists)
    #
    col_name = "summer_mean_ndvi_2020"

    ndvi_pts_gdf["ndvi_status"] = ndvi_pts_gdf[col_name].isna().map({True: "NA", False: "Not NA"})

    # Plot (similar to ggplot geom_sf)
    fig, ax = plt.subplots()
    ndvi_pts_gdf.plot(
        column="ndvi_status",
        categorical=True,
        legend=True,
        ax=ax
    )

    plt.title("NDVI Missingness")
    plt.show()

    # Identify a date in year to assess missingness for points outside
    # land extent
    # Variable names
    #
    varname_ndvi = f"summer_mean_ndvi_{year}"
    varname_evi  = f"summer_mean_evi_{year}"

    # Subset missing and available
    #
    ndvi_pts_missing = ndvi_pts_gdf[ndvi_pts_gdf[varname_ndvi].isna()]
    evi_pts_missing  = evi_pts_gdf[evi_pts_gdf[varname_evi].isna()]

    ndvi_pts_avail = ndvi_pts_gdf[~ndvi_pts_gdf[varname_ndvi].isna()]
    evi_pts_avail  = evi_pts_gdf[~evi_pts_gdf[varname_evi].isna()]

    # Rejoin updated data with those already including temp
    #
    ndvi_pts = pd.concat([ndvi_pts_avail, ndvi_pts_missing], ignore_index=True)
    evi_pts  = pd.concat([evi_pts_avail, evi_pts_missing], ignore_index=True)

    # Convert the extracted data to DataFrame and drop geometry
    #
    ndvi_pts_df = ndvi_pts.drop(["geometry", "ndvi_status"], axis=1).copy()
    evi_pts_df  = evi_pts.drop("geometry", axis=1).copy()

    # Extract columns relevant to MODIS data
    #
    ndvi_cols = [c for c in ndvi_pts_df.columns if c not in ["ID.1"] + list(extraction_pts.columns)]
    evi_cols  = [c for c in evi_pts_df.columns if c not in ["ID.1"] + list(extraction_pts.columns)]

    # Set names for MODIS variables based on input raster naming
    #
    ndvi_name = ndvi_all.name[:16]
    evi_name  = evi_all.name[:15]

    # Transpose the data frame to get time series format (long-form)
    #
    ndvi_long = ndvi_pts_df.melt(
        id_vars=[c for c in ndvi_pts_df.columns if c not in ndvi_cols],
        value_vars=ndvi_cols,
        var_name="date",
        value_name=ndvi_name
    )

    # Extract year from column names
    #
    ndvi_long["date"] = ndvi_long["date"].str.extract(r"(\d{4})$")

    evi_long = evi_pts_df.melt(
        id_vars=[c for c in evi_pts_df.columns if c not in evi_cols],
        value_vars=evi_cols,
        var_name="date",
        value_name=evi_name
    )

    evi_long["date"] = evi_long["date"].str.extract(r"(\d{4})$")

    # Keep only needed columns
    #
    evi_long = evi_long[["UniqueID", "date", evi_name]]

    # Join NDVI and EVI
    #
    MODIS_complete = pd.merge(
        ndvi_long,
        evi_long,
        on=["UniqueID", "date"],
        how="left"
    )

    ############################## County Aggregation ############################
    # In this step, we will use the extraction points to extract the MODIS grid cell
    # underlying each portion of a ward across the entire raster stack of values.
    # We again will follow the same process for each individual variable, and use 
    # a loop to conduct the processing
    #
    # Identify variables to aggregate
    #
    varnames = [c for c in MODIS_complete.columns 
                if c not in list(extraction_pts.columns) + ["date", "ID.1"]]

    finaloutput = None

    for i, var in enumerate(varnames):
        print(f"Now processing {var}")

        # Before we calculate the final weighted average of the MODIS measure, we need to check for missing data.
        # If a value is NA on one of the polygons, then it will give an underestimate
        # since the weights will no longer add to 1. Example: there are two
        # polygons, each with 50% area. If Tmax is 30 C in one and NA in the other, then
        # the area weighted average (which removes NA values) would give: (30 * 0.5) + (NA * 0.5) = 15 C.
        # Therefore, we need to re-weight the weights based on the availability of data.
        #
        # Subset available (non-missing)
        #
        avail_df = MODIS_complete[~MODIS_complete[var].isna()].copy()

        # Sum weights by group (agg_geo + date)
        #
        avail = (
            avail_df
            .groupby([agg_geo, "date"], as_index=False)["SpatWt"]
            .agg(sumfun)
            .rename(columns={"SpatWt": "SpatWt_sumfun"})
        )
     
        # Merge this value back into the longform MODIS data
        #
        MODIS_complete = MODIS_complete.merge(
            avail, on=[agg_geo, "date"], how="left"
        )

        # Re-weight the area weight by dividing by total available weight
        #
        MODIS_complete["SpatWt"] = (
            MODIS_complete["SpatWt"] / MODIS_complete["SpatWt_sumfun"]
        )

        # QC: check that the weights of *available data* all add to 1
        #
        check = (
            MODIS_complete[~MODIS_complete[var].isna()]
            .groupby([agg_geo, "date"])["SpatWt"]
            .agg(sumfun)
            .reset_index()
        )

        if not np.all(np.round(check["SpatWt"], 4) == 1):
            print("ERROR: weights do not sum to 1")
            break
        else:
            print(":) weights sum to 1")
            MODIS_complete = MODIS_complete.drop(columns=["SpatWt_sumfun"])

        # Multiply the variable of interest (here "newvarname") by the weighting value and then
        # sum up the resultant values within admin boundaries. This is an area-weighted average.
        # We will also divide by 100 million, as NDVI/EVI values range from -1 to 1 but are stored
        # as large whole numbers to preserve decimal points.
        #
        greenvar = f"{var}_Wt"
        MODIS_complete[greenvar] = (
            MODIS_complete[var] * MODIS_complete["SpatWt"] / 100000000
        )

        # Aggregate (area-weighted average)
        #
        final = (
            MODIS_complete
            .groupby([agg_geo, "date"], as_index=False)[greenvar]
            .agg(sumfun)
        )

        # Automated QC to confirm that the dimensions are correct
        #
        expected_rows = (
            len(extraction_pts[agg_geo].unique()) *
            len(MODIS_complete["date"].unique())
        )

        if len(final) != expected_rows:
            print("ERROR: incorrect dimensions of final df")
            break
        else:
            print(":) dimensions of final df are as expected")

        # Set name for output
        #
        final = final.rename(columns={greenvar: var})

        # Combine outputs
        #
        if i == 0:
            finaloutput = final
        else:
            finaloutput = finaloutput.merge(
                final, on=[agg_geo, "date"], how="left"
        )

    ####################### Quality Control of Output ############################

    # Print summary
    print(f"The final output has {finaloutput.shape[0]} rows.")
    print("The first few lines of the output are:")
    print(finaloutput.head())

    # Automated QC: missing data
    #
    missing_ndvi = finaloutput[finaloutput["summer_mean_ndvi"].isna()]
    missing_evi  = finaloutput[finaloutput["summer_mean_evi"].isna()]

    if len(missing_ndvi) > 0 or len(missing_evi) > 0:
        print("WARNING: Note the number of missing ward-summers by variable:")
        print(f"EVI mean: {len(missing_evi)}")
        print(f"NDVI mean: {len(missing_ndvi)}")
    
        print("The first few lines of missing EVI (if any):")
        print(missing_evi.head())
    
        print("The first few lines of missing NDVI (if any):")
        print(missing_ndvi.head())
    else:
        print(":) No missing greenness values!")

    # Automated QC: impossible greenness values
    #
    evi_errors = finaloutput[
        (finaloutput["summer_mean_evi"] < -1) |
        (finaloutput["summer_mean_evi"] > 1)
    ]

    ndvi_errors = finaloutput[
        (finaloutput["summer_mean_ndvi"] < -1) |
        (finaloutput["summer_mean_ndvi"] > 1)
    ]

    if len(evi_errors) > 0 or len(ndvi_errors) > 0:
        print("ERROR: impossible greenness values. Applicable rows printed below:")
        print(evi_errors)
        print(ndvi_errors)
    else:
        print(":) all greenness values are of correct *relative* magnitude")

    # Output results by year to output directory
    # Save CSV
    csv_path = f"{outdir}/county_agg_MODIS_{year}_ndvi_evi_region{region_in}.csv"
    finaloutput.to_csv(csv_path, index=False)

    # Save RDS equivalent (use pickle)
    pkl_path = f"{outdir}/county_agg_MODIS_{year}_ndvi_evi_region{region_in}.pkl"
    finaloutput.to_pickle(pkl_path)

   
 