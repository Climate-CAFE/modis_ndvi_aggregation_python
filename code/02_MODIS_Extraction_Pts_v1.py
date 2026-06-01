# Created by: Zach Popp
# Adapted by: Jinjie Liu
# Date Created: 04/06/2026
# Version Number: v1
# Date Modified: 
# Modifications:
#   Code modified from: https://github.com/Climate-CAFE/ERA5-daily-heat-aggregation-python
#
# **************************************************************** #
# ~~~~~~~  MODIS Re-Analysis Raster Aggregation Point      ~~~~~~~ #
# **************************************************************** #
#   Adapted from scripts developed by Keith Spangler, Muskaan Khemani for 
#       processing raster data onto polygon boundaries:
#       https://github.com/Climate-CAFE/population_weighting_raster_data/blob/main/Population_Weighting_Raster_to_Census_Units.R
#
# Overview:
#     Process MODIS rasters to administrative boundaries. This script is the 
#     first in a two-step raster processing process (following the steps to 
#     create annual NDVI and EVI in scripts 0-1). In this script we build
#     a polygon grid that intersects our polygons of interest against the grid
#     of MODIS NDVI and EVI inputs. This will be used to calculate area-weighted
#     estimates of greenness metrics at the polygon level

# Note need to install the latest version of packages to meet version requirement.
# To install GDAL for Python on Windows, first download binaries of gdal and python
# bindings from https://github.com/cgohlke/geospatial-wheels/releases. Then type:
# pip install C:\Users\liuji\Downloads\GDAL-3.9.2-cp310-cp310-win_amd64.whl, for
# example for GDAL version 3.9.2, python version 3.10, and 64 bits on Windows.

# Load required packages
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

# S2 is for computing distances, areas, etc. on a SPHERE (using
# geographic coordinates, i.e., lat/lon in decimal-degrees); no need for this
# extra computational processing time if using PROJECTED coordinates,
# since these are already mapped to a flat surface. Here, MODIS data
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

# %%%%%%%%%%%%%%%%%%%%%%% USER-DEFINED FUNCTION %%%%%%%%%%%%%%%%%%%%%%%%%%%% #

# Create a fishnet grid using GDAL
def make_fishnet(outputGridfn,xmin,xmax,ymin,ymax,rows,cols):
    # Calculate grid parameters
    xmin = float(xmin)
    xmax = float(xmax)
    ymin = float(ymin)
    ymax = float(ymax)
    gridWidth = float((xmax-xmin) / cols)
    gridHeight = float((ymax-ymin) / rows)

    # Start grid cell envelope
    ringXleftOrigin = xmin
    ringXrightOrigin = xmin + gridWidth
    ringYtopOrigin = ymax
    ringYbottomOrigin = ymax-gridHeight

    # Create the output shapefile
    outDriver = ogr.GetDriverByName('ESRI Shapefile')
    if os.path.exists(outputGridfn):
        os.remove(outputGridfn)
    outDataSource = outDriver.CreateDataSource(outputGridfn)
    outLayer = outDataSource.CreateLayer(outputGridfn, geom_type=ogr.wkbPolygon)
    # Add fields to the layer
    featureDefn = outLayer.GetLayerDefn()

    # Create grid cells
    countcols = 0
    while countcols < cols:
        countcols += 1

        # Reset envelope for rows
        ringYtop = ringYtopOrigin
        ringYbottom =ringYbottomOrigin
        countrows = 0

        while countrows < rows:
            countrows += 1
            ring = ogr.Geometry(ogr.wkbLinearRing)
            ring.AddPoint(ringXleftOrigin, ringYtop)
            ring.AddPoint(ringXrightOrigin, ringYtop)
            ring.AddPoint(ringXrightOrigin, ringYbottom)
            ring.AddPoint(ringXleftOrigin, ringYbottom)
            ring.AddPoint(ringXleftOrigin, ringYtop)
            poly = ogr.Geometry(ogr.wkbPolygon)
            poly.AddGeometry(ring)

            # Add new geom to layer
            outFeature = ogr.Feature(featureDefn)
            outFeature.SetGeometry(poly)
            outLayer.CreateFeature(outFeature)
            outFeature = None

            # New envelope for next poly
            ringYtop = ringYtop - gridHeight
            ringYbottom = ringYbottom - gridHeight

        # New envelope for next poly
        ringXleftOrigin = ringXleftOrigin + gridWidth
        ringXrightOrigin = ringXrightOrigin + gridWidth

    # Save and close DataSources
    outDataSource = None


# %%%%%%%%%%%%%%%%%%%%%%% USER-DEFINED PARAMETERS %%%%%%%%%%%%%%%%%%%%%%%%%%%% #
# Set up directories to read in and output data
#
dir_path = "D:\\CAFE_DATA_MANAGEMENT\\NDVI\\PythonApplication1\\PythonApplication1\\.data\\"
modis_dir = dir_path + "summer_mean\\"
points_dir = dir_path + "MODIS_Fishnet\\"

# LOAD Shapefile. This approach involves a US application for Suffolk County, 
# Massachusetts downloaded using geopandas. 
# Subset to the actual region of interest
#
region_in = "25025"

url = "https://www2.census.gov/geo/tiger/TIGER2020/TRACT/tl_2020_25_tract.zip"
input_shape = gpd.read_file(url)

# Filter Suffolk County (county FIPS = 025)
input_shape = input_shape[input_shape["COUNTYFP"] == "025"]

# Remove water - since we have masked out water in the MODIS data already,
# we don't want water to be included in NDVI aggregations later. For TIGER/Line
# shapefiles, we can just remove polygons that have a land area of 0.
# Remove water
#
input_shape = input_shape[input_shape["ALAND"] != 0]

# %%%%%%%%%%%%%%%%%%%%%%% DEVELOP GRID %%%%%%%%%%%%%%%%%%%%%%%%%%%% #
# Read in MODIS raster data
#
modis_files = glob.glob(os.path.join(modis_dir, '*mean*.tif'))

# We just need one layer, as the grid is the same across the board
#
modis_stack = rioxarray.open_rasterio(modis_files[0])

# %%%%%%%%%%%%%%%%%%%% CREATE A FISHNET GRID OF THE RASTER EXTENT %%%%%%%%%%%% #
#
# Here, we are making a shapefile that is a fishnet grid of the raster extent.
# It will essentially be a polygon of lines surrounding each MODIS cell.
#
# Reference/credit: https://gis.stackexchange.com/a/243585
#
modis_extent = modis_stack.rio.bounds()

xmin = modis_extent[0]
xmax = modis_extent[2]
ymin = modis_extent[1]
ymax = modis_extent[3]

height = modis_stack.rio.height
width = modis_stack.rio.width

modis_coords = [(xmin, ymin), (xmin, ymax), (xmax, ymax), (xmax, ymin), (xmin, ymin)]
modis_polygon = Polygon(modis_coords)

# Create fishnet of the MODIS polygon. This takes some time.
# And write fishnet to output for use in later scripts at the same time.
#
make_fishnet(os.path.join(points_dir, 'modis_fishnet.shp'), xmin,xmax,ymin,ymax,height,width)

# Set the CRS for the created fishnet shape file as the same one from the stacked raster files. 
#
new_crs = modis_stack.rio.crs.data  # Replace with the desired CRS

# %%%%%%%%%%%%%%%%%%%% FORM FISHNET-SHAPE UNION %%%%%%%%%%%%%%%%%%%%% #

# Rename geom column to geometry if necessary, to align with fishnet
#
if "geometry" not in input_shape.columns: 
    input_shape = input_shape.rename(columns = {"geom": "geometry"})

# Read in the fishnet created previously
#
modis_fishnet = gpd.read_file(os.path.join(points_dir, 'modis_fishnet.shp'))

#Match same coordinate reference system (CRS) between the fishnet and MODIS raster
#
modis_fishnet = modis_fishnet.set_crs(new_crs)

# Match the CRS of the wards shapefile to the fishnet and confirm match
#
input_shape = input_shape.to_crs(modis_fishnet.crs)

# Run check to ensure CRS are equal
#
assert input_shape.crs == modis_fishnet.crs, "ERROR: CRS's don't match."

# %%%%%%%%%%%%%%%%%% CREATE UNION BETWEEN FISHNET AND WARDS %%%%%%%%% #
# Reference/credit: https://stackoverflow.com/a/68713743
#
# Ensure geometries are valid
#
input_shape.geometry = input_shape.apply(lambda row: make_valid(row.geometry) if not explain_validity(row.geometry) == 'Valid Geometry' else row.geometry, axis=1)
modis_fishnet.geometry = modis_fishnet.apply(lambda row: make_valid(row.geometry) if not explain_validity(row.geometry) == 'Valid Geometry' else row.geometry, axis=1)

# Create the union between the fishnet and blocks layers
#
fishnetward = gpd.overlay(modis_fishnet, input_shape, how="union")
fishnetward['UniqueID'] = list(range(1, fishnetward.shape[0]+1))

# Automated QC -- Check to see if the union has introduced any geometry errors
#                 and fix as appropriate
#
try:
	fishnetward.apply(lambda row: make_valid(row.geometry) if not explain_validity(row.geometry) == 'Valid Geometry' else row.geometry, axis=1)
except Exception as e:
	print("An error occurred:", e)
	print("There is an issue with the geopandas object \n")
	print("..... Attempting fix \n")

	geo_types = fishnetward['geometry'].geom_type.unique()
	print("..... Geometry types in geopandas object 'fishnetward':", geo_types, "\n")

	for j in range(len(geo_types)):
		fishnetward_subset = fishnetward[fishnetward['geometry'].geom_type == geo_types[j]]
		if j == 0:
			updated_fishnetward = fishnetward_subset
			continue
		pd.concat([updated_fishnetward, fishnetward_subset], ignore_index=True)

	try:
		updated_fishnetward.apply(lambda row: make_valid(row.geometry) if not explain_validity(row.geometry) == 'Valid Geometry' else row.geometry, axis=1)
	except Exception as e:
		print("An error occurred:", e)
		print("..... ERROR NOT RESOLVED")
	else:
		print("..... :) issue has been fixed!")

		updated_fishnetward = updated_fishnetward.sort_values(by="UniqueID")
		result = np.isclose(updated_fishnetward['UniqueID'], fishnetward['UniqueID'])
		if all(result):
			print(":) unique ID's match. Reassigning 'updated_fishnetward' to 'fishnetward'")
			fishnetward = updated_fishnetward    
		else:
			print("ERROR: Unique IDs do not match") 
else:
	print('Nothing went wrong')


# Automated QC check -- ensure that there is a variable identifying the geographies
#                       that will be used for aggregation (here tracts). 
#                       Note that these variable names may change
#                       depending on the version and country used. 
# Specify name of the geographic identifier in your administrative boundary data
#
geo_name = "GEOID"

# Extract name from dataset
#
geo_id_var = fishnetward.filter(like=geo_name).columns.to_list()[0]

# Identify the polygons of the fishnet that do not intersect with the ward
# data; drop them.
#
before_dim = fishnetward.shape[0]
fishnetward = fishnetward[fishnetward[geo_id_var].notna()]
after_dim = fishnetward.shape[0]

print("Dropped", before_dim - after_dim, "polygons that do not intersect with census data")

# Some polygons formed in the union are incredibly small -- this adds unnecessary
# computation time without materially reducing error. Drop the small polygons.
# NOTE: Typically, when calculating areas of polygons, you would want to convert to
#       a projected CRS appropriate for your study domain. For the purpose of identifying
#       negligibly small areas to drop here, the error introduced by using geographic
#       coordinates for calculating area at this scale is negligible.
#
fishnetward['Area_m2'] = fishnetward['geometry'].area.astype(float)

fishnetward = fishnetward[fishnetward['Area_m2'] > 10]

# %%%%%%%%%%%%%%%%%%%%%%%%%%%% CONVERT POLYGON TO POINTS %%%%%%%%%%%%%%%%%%%%% #
#
# The final step is to create the extraction points. This is a point shapefile
# that will enable us to extract MODIS data from an entire stack of rasters rather
# than individually processing zonal statistics on each raster layer. 
#
# NOTE: This step throws a warning message related to using geographic coordinates 
#       rather than a projected CRS. This step is only placing a point inside the 
#       polygon to identify which MODIS grid cell we need to extract from; as all
#       of the input data are on the same CRS and the spatial scale of the polygons
#       is extremely small, this does not introduce substantive error.
#
fishnetward['geometry'] = fishnetward['geometry'].representative_point()
extraction_pts = fishnetward

# %%%%%%%%%%%%%%%%%%%%% CALCULATE LAND-AREA WEIGHTED AVG BY WARD %%%%%%%%%%%% #

# Get the total area by ward to calculate the spatial weight value (typically 1.0)
#
# Define a function to calculate sums such that if all values are NA then it returns
# NA rather than 0.
#
def sumfun(x):
	if x.isnull().all():
		return None
	else:
		return x.sum(skipna=True)

# Calculate the sum area by ward
#
ptstotal = extraction_pts.groupby(geo_id_var, as_index=False).agg({'Area_m2': lambda x: sumfun(x)})
ptstotal = ptstotal.rename(columns={'Area_m2': 'Area_m2.sumfun'})

# Merge area and calculate spatial weight of points
#
data_frames = [extraction_pts, ptstotal]
extraction_pts = reduce(lambda  left,right: pd.merge(left,right,on=[geo_id_var], how='left'), data_frames)

extraction_pts['SpatWt'] = extraction_pts['Area_m2'] / extraction_pts['Area_m2.sumfun']
extraction_pts = extraction_pts.drop(columns=["FID"], errors="ignore")
extraction_pts = extraction_pts.reset_index(drop=True)

# Build output path
output_path = f"{points_dir}/MODIS_extraction_pts.gpkg"

# Save extraction points
extraction_pts.to_file(output_path, driver="GPKG", mode='w')



