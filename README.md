<div align="center">

<img src="crates/torcdf-app/assets/torcdf-256.png" alt="TorCDF icon" width="128">

# TorCDF

**A fast viewer for netCDF, HDF5 and GRIB files on Windows.**

Open a file of any size, see what is in it, and turn a variable<br>
into an interactive map or plot in one or two clicks.

[![Release](https://img.shields.io/github/v/release/Baran-Oz/TorCDF?style=flat-square&color=3b82f6)](https://github.com/Baran-Oz/TorCDF/releases/latest)
[![Tests](https://img.shields.io/github/actions/workflow/status/Baran-Oz/TorCDF/ci.yml?branch=main&style=flat-square&label=tests)](https://github.com/Baran-Oz/TorCDF/actions/workflows/ci.yml)
[![Licence](https://img.shields.io/badge/licence-GPL--3.0--or--later-22c55e?style=flat-square)](LICENSE)
[![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011-0078d4?style=flat-square)](#install)
[![Rust](https://img.shields.io/badge/made%20with-Rust-dea584?style=flat-square&logo=rust&logoColor=white)](BUILDING.md)

**[Download the installer](https://github.com/Baran-Oz/TorCDF/releases/latest/download/TorCDF-setup.exe)** ·
[Portable exe](https://github.com/Baran-Oz/TorCDF/releases/latest/download/torcdf.exe) ·
[All releases](https://github.com/Baran-Oz/TorCDF/releases) ·
[Report a problem](https://github.com/Baran-Oz/TorCDF/issues)

<img src="assets/screenshots/map-wind.webp" alt="Wind speed over the North Atlantic and Europe from a GRIB2 file, with wind arrows, coastlines and borders" width="100%">

</div>

Nothing to install besides the app: no Java, no Python, no runtime. The netCDF-C and HDF5 libraries are built into the
single `torcdf.exe`.

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="assets/screenshots/time-series.webp" alt="A pop-up time series of sea surface temperature at a clicked point"></td>
    <td width="50%"><img src="assets/screenshots/mesh.webp" alt="Water depth on an unstructured mesh of San Diego Bay with the triangles outlined"></td>
  </tr>
  <tr>
    <td align="center"><b>Pop-up time series</b><br>Click a point to see its values over time</td>
    <td align="center"><b>Meshes</b><br>Unstructured meshes, with their triangles</td>
  </tr>
  <tr>
    <td><img src="assets/screenshots/calculation.webp" alt="The Calculate new variable window with a wind speed formula"></td>
    <td><img src="assets/screenshots/statistics.webp" alt="The Statistics window with a table and a histogram for a region"></td>
  </tr>
  <tr>
    <td align="center"><b>Calculation</b><br>Make variables from formulas</td>
    <td align="center"><b>Statistics</b><br>Numbers and a histogram for any selection</td>
  </tr>
</table>

## Features

| Feature | What it does |
|---|---|
| **Browse** | Groups, dimensions, variables and attributes. Files open instantly, because only the structure is read. |
| **Maps and plots** | Colour maps on a world map with coastlines and borders, line plots, images and tables. Pan, zoom, and step through time and levels. |
| **Arrows** | Vector pairs such as u/v wind or currents, including rotated and staggered grids. |
| **Time series** | Click a point on the map to see its values over time. |
| **Animation** | Play through time, with adjustable speed and looping. |
| **Meshes** | Unstructured triangle and polygon meshes on the map, in degrees or projected coordinates. Turn on **Mesh lines** to see the triangles themselves. |
| **Calculation** | Make your own variables from formulas (<kbd>Ctrl</kbd>+<kbd>K</kbd>). |
| **Extract** | Cut variables by time, region and other ranges, and save them as netCDF-4, keeping attributes, coordinates and compression (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>E</kbd>). |
| **Statistics** | Count, minimum and maximum (with where and when), mean, standard deviation, percentiles and a histogram over any selection (<kbd>Ctrl</kbd>+<kbd>I</kbd>). |
| **Export** | PNG images of the plot. |
| **Looks** | Light and dark. |
| **Updates** | Checks for a new version once a day and installs it in one click (**Help → Check for updates**). |

**Help → Keyboard shortcuts** (<kbd>F1</kbd>) in the app lists all the shortcuts.

<details>
<summary><b>Extract: cut out a region and save it as netCDF-4</b></summary>
<br>
<img src="assets/screenshots/extract.webp" alt="The Extract window with three variables chosen and a region drawn on the map" width="100%">
</details>

## Formats

| Format | What is read |
|---|---|
| **netCDF** | netCDF-3 and netCDF-4 |
| **HDF5** | Plain HDF5 |
| **GRIB2** | Regular, Gaussian, rotated, Lambert, polar stereographic, Mercator and Albers grids; simple, complex, JPEG 2000, PNG and CCSDS packing |
| **GRIB1** | Regular latitude/longitude grids |
| **Meshes** | UGRID meshes in netCDF, with values on nodes or faces, in degrees, UTM or other common projections |

GRIB fields are arranged as variables over time, level and ensemble member, so maps, plots, time series, Calculation,
Statistics and Extract work on them too.

**Not supported yet:** reduced Gaussian grids and spectral fields in GRIB; on meshes, values on edges, arrows, cropping
by region, and projections such as the Dutch RD New.

## Install

Windows 10 or 11, 64-bit. The installer installs TorCDF for you only (no admin rights needed), or for all users if
you choose that on its first page.

**Installer:** download and run
[TorCDF-setup.exe](https://github.com/Baran-Oz/TorCDF/releases/latest/download/TorCDF-setup.exe).

**Without installing:** download [torcdf.exe](https://github.com/Baran-Oz/TorCDF/releases/latest/download/torcdf.exe)
and run it.

**PowerShell:** download, check the checksum and install silently for the current user:

```powershell
irm https://github.com/Baran-Oz/TorCDF/releases/latest/download/install.ps1 | iex
```

**curl** (Command Prompt): download and run the installer:

```bat
curl -L -o "%TEMP%\TorCDF-setup.exe" https://github.com/Baran-Oz/TorCDF/releases/latest/download/TorCDF-setup.exe && "%TEMP%\TorCDF-setup.exe"
```

**winget** (coming soon):

```
winget install Baran-Oz.TorCDF
```

> [!NOTE]
> The installer is not code-signed yet. Windows SmartScreen may say "Windows protected your PC": click
> **More info → Run anyway**. The checksums are in `SHA256SUMS.txt` on the
> [Releases page](https://github.com/Baran-Oz/TorCDF/releases/latest).

<details>
<summary><b>Updates, opening files with TorCDF, and uninstalling</b></summary>

- **Updates:** once a day, when it starts, TorCDF asks GitHub for the latest release. It sends nothing about your files
  (GitHub sees your IP address and TorCDF's version, as with any download). When there is a new version, **Update** appears at the right of the menu bar, with the release notes; its **Update** button downloads the installer, checks its checksum and
  installs it, and TorCDF opens again. Turn the daily check off under **File → Settings → Updates**; **Help → Check for
  updates** still works. `torcdf.exe` run without installing opens the download page instead.

- The installer offers to open `.nc` files with TorCDF (untick it to leave `.nc` files alone). If you picked another
  app for `.nc` files with **Open with → Always**, Windows keeps that choice; use **Open with → Choose another app**
  to switch to TorCDF.
- TorCDF also appears under "Open with" for `.nc4`, `.h5` and `.hdf5` files. For GRIB files, use **File → Open** or
  drop them on the window.
- Uninstall from **Settings → Apps**. Your settings in `%APPDATA%\TorCDF` are kept.

</details>

## Build from source

See [BUILDING.md](BUILDING.md).

## Licence

Copyright (C) 2026 Baran Oz.

TorCDF is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It
is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY. See [LICENSE](LICENSE).

The third-party software TorCDF includes is listed, with its licences, in
[THIRD_PARTY_LICENSES.txt](crates/torcdf-app/assets/THIRD_PARTY_LICENSES.txt). The coastlines and borders are from
Natural Earth (public domain).

The screenshots show NOAA GFS forecasts, NOAA OISST sea surface temperature, and the San Diego mesh from the
[xugrid](https://github.com/Deltares/xugrid) sample data (with its UTM zone added).
