#!/usr/bin/env python3
"""
Download ERA5 data with 20 variables for FourCastNet training
Based on standard FourCastNet configuration

Surface variables (4):
- 2m_temperature
- 10m_u_component_of_wind
- 10m_v_component_of_wind
- mean_sea_level_pressure

Pressure level variables (16 = 4 vars × 4 levels):
- geopotential, temperature, u/v wind at 1000, 850, 500, 250 hPa
"""

import cdsapi
import os
import h5py
import numpy as np
from pathlib import Path

# Configuration
YEARS = ['2018']  # Start with 1 year, can expand to ['2017', '2018', '2019', '2020']
OUTPUT_DIR = '/work/ukadri/nvidia_fourcast_net/data/hdf5_20var'
TRAIN_DIR = f'{OUTPUT_DIR}/train'
STATS_DIR = f'{OUTPUT_DIR}/stats'

# Create directories
os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(STATS_DIR, exist_ok=True)

# Surface level variables (4)
SURFACE_VARS = [
    '2m_temperature',
    '10m_u_component_of_wind',
    '10m_v_component_of_wind',
    'mean_sea_level_pressure',
]

# Pressure level variables (4 vars × 4 levels = 16)
PRESSURE_VARS = [
    'geopotential',
    'temperature',
    'u_component_of_wind',
    'v_component_of_wind',
]

PRESSURE_LEVELS = ['1000', '850', '500', '250']

def download_surface_data(year):
    """Download surface level variables"""
    c = cdsapi.Client()

    output_file = f'{OUTPUT_DIR}/surface_{year}.nc'

    print(f"Downloading surface variables for {year}...")
    c.retrieve(
        'reanalysis-era5-single-levels',
        {
            'product_type': 'reanalysis',
            'variable': SURFACE_VARS,
            'year': year,
            'month': [f'{m:02d}' for m in range(1, 13)],
            'day': [f'{d:02d}' for d in range(1, 32)],
            'time': ['00:00', '06:00', '12:00', '18:00'],
            'format': 'netcdf',
            'grid': '0.25/0.25',  # 0.25 degree resolution = 721x1440
        },
        output_file
    )

    return output_file

def download_pressure_data(year):
    """Download pressure level variables"""
    c = cdsapi.Client()

    output_file = f'{OUTPUT_DIR}/pressure_{year}.nc'

    print(f"Downloading pressure level variables for {year}...")
    c.retrieve(
        'reanalysis-era5-pressure-levels',
        {
            'product_type': 'reanalysis',
            'variable': PRESSURE_VARS,
            'pressure_level': PRESSURE_LEVELS,
            'year': year,
            'month': [f'{m:02d}' for m in range(1, 13)],
            'day': [f'{d:02d}' for d in range(1, 32)],
            'time': ['00:00', '06:00', '12:00', '18:00'],
            'format': 'netcdf',
            'grid': '0.25/0.25',
        },
        output_file
    )

    return output_file

def convert_to_hdf5(year, surface_file, pressure_file):
    """Convert NetCDF to HDF5 with proper channel ordering"""
    import xarray as xr

    print(f"Converting {year} to HDF5...")

    # Load both datasets
    surface_ds = xr.open_dataset(surface_file)
    pressure_ds = xr.open_dataset(pressure_file)

    # Extract surface variables (4 channels)
    surface_data = []
    for var in SURFACE_VARS:
        data = surface_ds[var].values
        # Shape: (time, lat, lon)
        surface_data.append(data)

    # Extract pressure level variables (16 channels)
    pressure_data = []
    for var in PRESSURE_VARS:
        for level in PRESSURE_LEVELS:
            # Select specific pressure level
            data = pressure_ds[var].sel(level=int(level)).values
            # Shape: (time, lat, lon)
            pressure_data.append(data)

    # Combine all channels: (time, channels, lat, lon)
    all_data = np.stack(surface_data + pressure_data, axis=1)

    print(f"Data shape: {all_data.shape}")  # Should be (1464, 20, 721, 1440) for 2018

    # Save to HDF5
    h5_file = f'{TRAIN_DIR}/{year}.h5'
    with h5py.File(h5_file, 'w') as f:
        f.create_dataset('fields', data=all_data, compression='gzip')

    print(f"Saved to {h5_file}")

    # Cleanup NetCDF files
    os.remove(surface_file)
    os.remove(pressure_file)

    return all_data

def compute_statistics(all_years_data):
    """Compute global mean and std across all data"""
    print("Computing normalization statistics...")

    # Concatenate all years
    combined = np.concatenate(all_years_data, axis=0)

    # Compute per-channel statistics
    # Shape: (total_time, 20, 721, 1440)
    global_means = combined.mean(axis=(0, 2, 3))  # Mean over time, lat, lon
    global_stds = combined.std(axis=(0, 2, 3))    # Std over time, lat, lon

    # Reshape to match expected format: (1, channels, 1, 1)
    global_means = global_means.reshape(1, 20, 1, 1)
    global_stds = global_stds.reshape(1, 20, 1, 1)

    # Save statistics
    np.save(f'{STATS_DIR}/global_means.npy', global_means)
    np.save(f'{STATS_DIR}/global_stds.npy', global_stds)

    print(f"Statistics saved:")
    print(f"  Means shape: {global_means.shape}")
    print(f"  Stds shape: {global_stds.shape}")
    print(f"  Mean values: {global_means.squeeze()[:5]}")  # Show first 5
    print(f"  Std values: {global_stds.squeeze()[:5]}")

def main():
    print("=" * 80)
    print("ERA5 20-Variable Dataset Download for FourCastNet")
    print("=" * 80)
    print(f"\nYears: {YEARS}")
    print(f"Surface variables: {len(SURFACE_VARS)}")
    print(f"Pressure variables: {len(PRESSURE_VARS)} vars × {len(PRESSURE_LEVELS)} levels = {len(PRESSURE_VARS) * len(PRESSURE_LEVELS)}")
    print(f"Total channels: {len(SURFACE_VARS) + len(PRESSURE_VARS) * len(PRESSURE_LEVELS)}")
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("=" * 80)

    all_years_data = []

    for year in YEARS:
        print(f"\nProcessing year {year}...")

        # Download data
        surface_file = download_surface_data(year)
        pressure_file = download_pressure_data(year)

        # Convert to HDF5
        year_data = convert_to_hdf5(year, surface_file, pressure_file)
        all_years_data.append(year_data)

    # Compute normalization statistics
    compute_statistics(all_years_data)

    print("\n" + "=" * 80)
    print("Download and processing complete!")
    print("=" * 80)
    print(f"\nTraining data: {TRAIN_DIR}/")
    print(f"Statistics: {STATS_DIR}/")
    print("\nNext steps:")
    print("1. Update config to use 20 channels")
    print("2. Point train_dir to the new data directory")
    print("3. Start training with the full variable set")

if __name__ == '__main__':
    main()
