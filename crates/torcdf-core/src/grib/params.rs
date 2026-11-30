//! What GRIB codes mean: parameters (name, description, units, CF standard
//! name) and level types. Names are the usual abbreviations: NCEP's for WMO
//! parameters, ECMWF's for its own GRIB1 tables.

/// A parameter: short name, description, units, CF standard name ("" if none).
pub(super) type Param = (&'static str, &'static str, &'static str, &'static str);

/// WMO's GRIB2 parameters: discipline, category, number (code table 4.2).
fn wmo2(discipline: u8, category: u8, number: u8) -> Option<Param> {
    Some(match (discipline, category, number) {
        // Temperature
        (0, 0, 0) => ("TMP", "Temperature", "K", "air_temperature"),
        (0, 0, 1) => ("VTMP", "Virtual temperature", "K", "virtual_temperature"),
        (0, 0, 2) => ("POT", "Potential temperature", "K", "air_potential_temperature"),
        (0, 0, 3) => ("EPOT", "Pseudo-adiabatic potential temperature", "K", ""),
        (0, 0, 4) => ("TMAX", "Maximum temperature", "K", "air_temperature"),
        (0, 0, 5) => ("TMIN", "Minimum temperature", "K", "air_temperature"),
        (0, 0, 6) => ("DPT", "Dew point temperature", "K", "dew_point_temperature"),
        (0, 0, 7) => ("DEPR", "Dew point depression", "K", ""),
        (0, 0, 8) => ("LAPR", "Lapse rate", "K m-1", ""),
        (0, 0, 10) => ("LHTFL", "Latent heat net flux", "W m-2", ""),
        (0, 0, 11) => ("SHTFL", "Sensible heat net flux", "W m-2", ""),
        (0, 0, 17) => ("SKINT", "Skin temperature", "K", "surface_temperature"),
        (0, 0, 21) => ("APTMP", "Apparent temperature", "K", ""),
        // Moisture
        (0, 1, 0) => ("SPFH", "Specific humidity", "kg kg-1", "specific_humidity"),
        (0, 1, 1) => ("RH", "Relative humidity", "%", "relative_humidity"),
        (0, 1, 2) => ("MIXR", "Humidity mixing ratio", "kg kg-1", "humidity_mixing_ratio"),
        (0, 1, 3) => ("PWAT", "Precipitable water", "kg m-2", "atmosphere_mass_content_of_water_vapor"),
        (0, 1, 7) => ("PRATE", "Precipitation rate", "kg m-2 s-1", "precipitation_flux"),
        (0, 1, 8) => ("APCP", "Total precipitation", "kg m-2", "precipitation_amount"),
        (0, 1, 9) => ("NCPCP", "Large-scale precipitation", "kg m-2", ""),
        (0, 1, 10) => ("ACPCP", "Convective precipitation", "kg m-2", "convective_precipitation_amount"),
        (0, 1, 11) => ("SNOD", "Snow depth", "m", "surface_snow_thickness"),
        (0, 1, 13) => ("WEASD", "Water equivalent of accumulated snow depth", "kg m-2", "surface_snow_amount"),
        (0, 1, 22) => ("CLMR", "Cloud mixing ratio", "kg kg-1", ""),
        (0, 1, 23) => ("ICMR", "Ice water mixing ratio", "kg kg-1", ""),
        (0, 1, 24) => ("RWMR", "Rain mixing ratio", "kg kg-1", ""),
        (0, 1, 25) => ("SNMR", "Snow mixing ratio", "kg kg-1", ""),
        (0, 1, 32) => ("GRLE", "Graupel mixing ratio", "kg kg-1", ""),
        (0, 1, 52) => ("TPRATE", "Total precipitation rate", "kg m-2 s-1", "precipitation_flux"),
        // Momentum
        (0, 2, 0) => ("WDIR", "Wind direction (from which blowing)", "degree", "wind_from_direction"),
        (0, 2, 1) => ("WIND", "Wind speed", "m s-1", "wind_speed"),
        (0, 2, 2) => ("UGRD", "U component of wind", "m s-1", "eastward_wind"),
        (0, 2, 3) => ("VGRD", "V component of wind", "m s-1", "northward_wind"),
        (0, 2, 4) => ("STRM", "Stream function", "m2 s-1", ""),
        (0, 2, 5) => ("VPOT", "Velocity potential", "m2 s-1", ""),
        (0, 2, 8) => ("VVEL", "Vertical velocity (pressure)", "Pa s-1", "lagrangian_tendency_of_air_pressure"),
        (0, 2, 9) => ("DZDT", "Vertical velocity (geometric)", "m s-1", "upward_air_velocity"),
        (0, 2, 10) => ("ABSV", "Absolute vorticity", "s-1", ""),
        (0, 2, 11) => ("ABSD", "Absolute divergence", "s-1", ""),
        (0, 2, 12) => ("RELV", "Relative vorticity", "s-1", "atmosphere_relative_vorticity"),
        (0, 2, 13) => ("RELD", "Relative divergence", "s-1", "divergence_of_wind"),
        (0, 2, 14) => ("PVORT", "Potential vorticity", "K m2 kg-1 s-1", ""),
        (0, 2, 17) => ("UFLX", "Momentum flux, U component", "N m-2", ""),
        (0, 2, 18) => ("VFLX", "Momentum flux, V component", "N m-2", ""),
        (0, 2, 22) => ("GUST", "Wind speed (gust)", "m s-1", "wind_speed_of_gust"),
        (0, 2, 23) => ("UGUST", "U component of wind (gust)", "m s-1", ""),
        (0, 2, 24) => ("VGUST", "V component of wind (gust)", "m s-1", ""),
        // Mass
        (0, 3, 0) => ("PRES", "Pressure", "Pa", "air_pressure"),
        (0, 3, 1) => ("PRMSL", "Pressure reduced to mean sea level", "Pa", "air_pressure_at_mean_sea_level"),
        (0, 3, 3) => ("ICAHT", "ICAO standard atmosphere reference height", "m", ""),
        (0, 3, 4) => ("GP", "Geopotential", "m2 s-2", "geopotential"),
        (0, 3, 5) => ("HGT", "Geopotential height", "gpm", "geopotential_height"),
        (0, 3, 6) => ("DIST", "Geometric height", "m", ""),
        (0, 3, 10) => ("DEN", "Density", "kg m-3", "air_density"),
        (0, 3, 18) => ("HPBL", "Planetary boundary layer height", "m", "atmosphere_boundary_layer_thickness"),
        // Radiation and cloud
        (0, 4, 7) => ("DSWRF", "Downward short-wave radiation flux", "W m-2", ""),
        (0, 4, 8) => ("USWRF", "Upward short-wave radiation flux", "W m-2", ""),
        (0, 4, 9) => ("NSWRF", "Net short-wave radiation flux", "W m-2", ""),
        (0, 5, 3) => ("DLWRF", "Downward long-wave radiation flux", "W m-2", ""),
        (0, 5, 4) => ("ULWRF", "Upward long-wave radiation flux", "W m-2", ""),
        (0, 5, 5) => ("NLWRF", "Net long-wave radiation flux", "W m-2", ""),
        (0, 6, 1) => ("TCDC", "Total cloud cover", "%", "cloud_area_fraction"),
        (0, 6, 2) => ("CDCON", "Convective cloud cover", "%", ""),
        (0, 6, 3) => ("LCDC", "Low cloud cover", "%", "low_type_cloud_area_fraction"),
        (0, 6, 4) => ("MCDC", "Medium cloud cover", "%", "medium_type_cloud_area_fraction"),
        (0, 6, 5) => ("HCDC", "High cloud cover", "%", "high_type_cloud_area_fraction"),
        (0, 6, 6) => ("CWAT", "Cloud water", "kg m-2", ""),
        // Stability
        (0, 7, 6) => ("CAPE", "Convective available potential energy", "J kg-1", ""),
        (0, 7, 7) => ("CIN", "Convective inhibition", "J kg-1", ""),
        (0, 7, 8) => ("HLCY", "Storm relative helicity", "m2 s-2", ""),
        // Trace gases, radar, physical properties
        (0, 14, 0) => ("TOZNE", "Total ozone", "DU", ""),
        (0, 14, 1) => ("O3MR", "Ozone mixing ratio", "kg kg-1", ""),
        (0, 16, 4) => ("REFD", "Reflectivity", "dBZ", ""),
        (0, 16, 5) => ("REFC", "Composite reflectivity", "dBZ", ""),
        (0, 19, 0) => ("VIS", "Visibility", "m", "visibility_in_air"),
        (0, 19, 1) => ("ALBDO", "Albedo", "%", "surface_albedo"),
        // Hydrology and land surface
        (1, 0, 5) => ("BGRUN", "Baseflow-groundwater runoff", "kg m-2", ""),
        (1, 0, 6) => ("SSRUN", "Storm surface runoff", "kg m-2", ""),
        (0, 1, 37) => ("CPRAT", "Convective precipitation rate", "kg m-2 s-1", ""),
        (0, 1, 39) => ("CPOFP", "Percent frozen precipitation", "%", ""),
        (10, 2, 6) => ("ICEG", "Ice growth rate", "m s-1", ""),
        (10, 2, 8) => ("ICETMP", "Ice temperature", "K", "sea_ice_temperature"),
        (2, 0, 5) => ("WATR", "Water runoff", "kg m-2", ""),
        (2, 3, 0) => ("SOTYP", "Soil type", "1", ""),
        (2, 4, 2) => ("HINDEX", "Haines index", "1", ""),
        (2, 0, 0) => ("LAND", "Land cover (1 = land, 0 = sea)", "1", "land_binary_mask"),
        (2, 0, 1) => ("SFCR", "Surface roughness", "m", "surface_roughness_length"),
        (2, 0, 2) => ("TSOIL", "Soil temperature", "K", "soil_temperature"),
        (2, 0, 4) => ("VEG", "Vegetation", "%", ""),
        // Ocean waves
        (10, 0, 3) => {
            ("HTSGW", "Significant height of combined wind waves and swell", "m", "sea_surface_wave_significant_height")
        }
        (10, 0, 4) => ("WVDIR", "Direction of wind waves", "degree", "sea_surface_wind_wave_from_direction"),
        (10, 0, 5) => ("WVHGT", "Significant height of wind waves", "m", "sea_surface_wind_wave_significant_height"),
        (10, 0, 6) => ("WVPER", "Mean period of wind waves", "s", "sea_surface_wind_wave_mean_period"),
        (10, 0, 7) => ("SWDIR", "Direction of swell waves", "degree", "sea_surface_swell_wave_from_direction"),
        (10, 0, 8) => {
            ("SWELL", "Significant height of swell waves", "m", "sea_surface_swell_wave_significant_height")
        }
        (10, 0, 9) => ("SWPER", "Mean period of swell waves", "s", "sea_surface_swell_wave_mean_period"),
        (10, 0, 10) => ("DIRPW", "Primary wave direction", "degree", ""),
        (10, 0, 11) => ("PERPW", "Primary wave mean period", "s", ""),
        (10, 0, 14) => ("MWSDIR", "Direction of combined wind waves and swell", "degree", ""),
        (10, 0, 15) => ("MWSPER", "Mean period of combined wind waves and swell", "s", ""),
        // Currents, ice, sea surface, sub-surface
        (10, 1, 0) => ("DIRC", "Current direction", "degree", ""),
        (10, 1, 1) => ("SPC", "Current speed", "m s-1", "sea_water_speed"),
        (10, 1, 2) => ("UOGRD", "U component of current", "m s-1", "eastward_sea_water_velocity"),
        (10, 1, 3) => ("VOGRD", "V component of current", "m s-1", "northward_sea_water_velocity"),
        (10, 2, 0) => ("ICEC", "Ice cover", "1", "sea_ice_area_fraction"),
        (10, 2, 1) => ("ICETK", "Ice thickness", "m", "sea_ice_thickness"),
        (10, 3, 0) => ("WTMP", "Water temperature", "K", "sea_surface_temperature"),
        (10, 3, 1) => ("DSLM", "Deviation of sea level from mean", "m", ""),
        (10, 4, 3) => ("SALIN", "Salinity", "kg kg-1", ""),
        (10, 4, 18) => ("WTMPC", "Water temperature", "K", "sea_water_temperature"),
        (10, 4, 21) => ("SALTY", "Salinity", "1e-3", "sea_water_practical_salinity"),
        _ => return None,
    })
}

/// NCEP's own codes (numbers from 192).
fn ncep2(discipline: u8, category: u8, number: u8) -> Option<Param> {
    Some(match (discipline, category, number) {
        (0, 1, 192) => ("CRAIN", "Categorical rain", "1", ""),
        (0, 1, 193) => ("CFRZR", "Categorical freezing rain", "1", ""),
        (0, 1, 194) => ("CICEP", "Categorical ice pellets", "1", ""),
        (0, 1, 195) => ("CSNOW", "Categorical snow", "1", ""),
        (0, 1, 196) => ("CPRAT", "Convective precipitation rate", "kg m-2 s-1", ""),
        (0, 2, 192) => ("VWSH", "Vertical speed shear", "s-1", ""),
        (0, 2, 194) => ("USTM", "U component of storm motion", "m s-1", ""),
        (0, 2, 195) => ("VSTM", "V component of storm motion", "m s-1", ""),
        (0, 3, 192) => ("MSLET", "Mean sea level pressure (Eta reduction)", "Pa", ""),
        (0, 3, 196) => ("HPBL", "Planetary boundary layer height", "m", "atmosphere_boundary_layer_thickness"),
        (0, 4, 192) => ("DSWRF", "Downward short-wave radiation flux", "W m-2", ""),
        (0, 4, 193) => ("USWRF", "Upward short-wave radiation flux", "W m-2", ""),
        (0, 5, 192) => ("DLWRF", "Downward long-wave radiation flux", "W m-2", ""),
        (0, 5, 193) => ("ULWRF", "Upward long-wave radiation flux", "W m-2", ""),
        (0, 7, 192) => ("LFTX", "Surface lifted index", "K", ""),
        (0, 7, 193) => ("4LFTX", "Best (4 layer) lifted index", "K", ""),
        (0, 14, 192) => ("O3MR", "Ozone mixing ratio", "kg kg-1", ""),
        (0, 16, 195) => ("REFD", "Derived radar reflectivity", "dBZ", ""),
        (0, 16, 196) => ("REFC", "Composite reflectivity", "dBZ", ""),
        (1, 0, 193) => ("WATR", "Water runoff", "kg m-2", ""),
        (2, 0, 192) => ("SOILW", "Volumetric soil moisture content", "1", ""),
        (0, 1, 200) => ("PEVPR", "Potential evaporation rate", "W m-2", ""),
        (0, 2, 197) => ("FRICV", "Friction velocity", "m s-1", ""),
        (0, 2, 224) => ("VRATE", "Ventilation rate", "m2 s-1", ""),
        (0, 3, 194) => ("UGWD", "Zonal flux of gravity wave stress", "N m-2", ""),
        (0, 3, 195) => ("VGWD", "Meridional flux of gravity wave stress", "N m-2", ""),
        (0, 3, 200) => ("PLPL", "Pressure of level from which parcel was lifted", "Pa", ""),
        (0, 6, 193) => ("CWORK", "Cloud work function", "J kg-1", ""),
        (0, 6, 201) => ("SUNSD", "Sunshine duration", "s", ""),
        (2, 0, 193) => ("GFLUX", "Ground heat flux", "W m-2", ""),
        (2, 0, 196) => ("CNWAT", "Plant canopy surface water", "kg m-2", ""),
        (2, 0, 201) => ("WILT", "Wilting point", "1", ""),
        (2, 3, 192) => ("SOILL", "Liquid volumetric soil moisture (non-frozen)", "1", ""),
        (2, 3, 203) => ("FLDCP", "Field capacity", "1", ""),
        _ => return None,
    })
}

/// GRIB2 parameter of `center`. Categories and numbers from 192 are each
/// centre's own: the same code is freezing rain at NCEP and total
/// precipitation at ECMWF, so they are only named for centres known here.
pub(super) fn grib2(center: u16, discipline: u8, category: u8, number: u8) -> Option<Param> {
    if discipline < 192 && category < 192 && number < 192 {
        return wmo2(discipline, category, number);
    }
    match (center, discipline, category, number) {
        // NCEP and the NOAA centres that share its tables.
        (7 | 8 | 54 | 59 | 161, ..) => ncep2(discipline, category, number),
        (98, 0, 1, 193) => Some(("tp", "Total precipitation", "m", "")),
        _ => None,
    }
}

/// ECMWF's GRIB1 table 128, with the names its netCDF files use.
fn ecmwf128(number: u8) -> Option<Param> {
    Some(match number {
        31 => ("siconc", "Sea ice area fraction", "1", "sea_ice_area_fraction"),
        33 => ("rsn", "Snow density", "kg m-3", "snow_density"),
        34 => ("sst", "Sea surface temperature", "K", "sea_surface_temperature"),
        39 => ("swvl1", "Volumetric soil water layer 1", "m3 m-3", ""),
        40 => ("swvl2", "Volumetric soil water layer 2", "m3 m-3", ""),
        41 => ("swvl3", "Volumetric soil water layer 3", "m3 m-3", ""),
        42 => ("swvl4", "Volumetric soil water layer 4", "m3 m-3", ""),
        49 => ("fg10", "Maximum 10 metre wind gust since previous post-processing", "m s-1", ""),
        59 => ("cape", "Convective available potential energy", "J kg-1", ""),
        60 => ("pv", "Potential vorticity", "K m2 kg-1 s-1", ""),
        129 => ("z", "Geopotential", "m2 s-2", "geopotential"),
        130 => ("t", "Temperature", "K", "air_temperature"),
        131 => ("u", "U component of wind", "m s-1", "eastward_wind"),
        132 => ("v", "V component of wind", "m s-1", "northward_wind"),
        133 => ("q", "Specific humidity", "kg kg-1", "specific_humidity"),
        134 => ("sp", "Surface pressure", "Pa", "surface_air_pressure"),
        135 => ("w", "Vertical velocity", "Pa s-1", "lagrangian_tendency_of_air_pressure"),
        136 => ("tcw", "Total column water", "kg m-2", ""),
        137 => ("tcwv", "Total column water vapour", "kg m-2", "atmosphere_mass_content_of_water_vapor"),
        138 => ("vo", "Vorticity (relative)", "s-1", "atmosphere_relative_vorticity"),
        139 => ("stl1", "Soil temperature level 1", "K", "soil_temperature"),
        141 => ("sd", "Snow depth", "m of water equivalent", "lwe_thickness_of_surface_snow_amount"),
        142 => ("lsp", "Large-scale precipitation", "m", ""),
        143 => ("cp", "Convective precipitation", "m", ""),
        144 => ("sf", "Snowfall", "m of water equivalent", ""),
        146 => ("sshf", "Surface sensible heat flux", "J m-2", ""),
        147 => ("slhf", "Surface latent heat flux", "J m-2", ""),
        151 => ("msl", "Mean sea level pressure", "Pa", "air_pressure_at_mean_sea_level"),
        155 => ("d", "Divergence", "s-1", "divergence_of_wind"),
        156 => ("gh", "Geopotential height", "gpm", "geopotential_height"),
        157 => ("r", "Relative humidity", "%", "relative_humidity"),
        159 => ("blh", "Boundary layer height", "m", "atmosphere_boundary_layer_thickness"),
        164 => ("tcc", "Total cloud cover", "1", "cloud_area_fraction"),
        165 => ("u10", "10 metre U wind component", "m s-1", "eastward_wind"),
        166 => ("v10", "10 metre V wind component", "m s-1", "northward_wind"),
        167 => ("t2m", "2 metre temperature", "K", "air_temperature"),
        168 => ("d2m", "2 metre dewpoint temperature", "K", "dew_point_temperature"),
        169 => ("ssrd", "Surface short-wave radiation downwards", "J m-2", ""),
        170 => ("stl2", "Soil temperature level 2", "K", "soil_temperature"),
        172 => ("lsm", "Land-sea mask", "1", "land_binary_mask"),
        173 => ("sr", "Surface roughness", "m", "surface_roughness_length"),
        175 => ("strd", "Surface long-wave radiation downwards", "J m-2", ""),
        176 => ("ssr", "Surface net short-wave radiation", "J m-2", ""),
        177 => ("str", "Surface net long-wave radiation", "J m-2", ""),
        178 => ("tsr", "Top net short-wave radiation", "J m-2", ""),
        179 => ("ttr", "Top net long-wave radiation", "J m-2", ""),
        180 => ("ewss", "Eastward turbulent surface stress", "N m-2 s", ""),
        181 => ("nsss", "Northward turbulent surface stress", "N m-2 s", ""),
        182 => ("e", "Evaporation", "m of water equivalent", ""),
        183 => ("stl3", "Soil temperature level 3", "K", "soil_temperature"),
        186 => ("lcc", "Low cloud cover", "1", "low_type_cloud_area_fraction"),
        187 => ("mcc", "Medium cloud cover", "1", "medium_type_cloud_area_fraction"),
        188 => ("hcc", "High cloud cover", "1", "high_type_cloud_area_fraction"),
        201 => ("mx2t", "Maximum temperature at 2 metres since previous post-processing", "K", ""),
        202 => ("mn2t", "Minimum temperature at 2 metres since previous post-processing", "K", ""),
        203 => ("o3", "Ozone mass mixing ratio", "kg kg-1", ""),
        205 => ("ro", "Runoff", "m", ""),
        206 => ("tco3", "Total column ozone", "kg m-2", ""),
        228 => ("tp", "Total precipitation", "m", ""),
        235 => ("skt", "Skin temperature", "K", "surface_temperature"),
        236 => ("stl4", "Soil temperature level 4", "K", "soil_temperature"),
        238 => ("tsn", "Temperature of snow layer", "K", ""),
        246 => ("clwc", "Specific cloud liquid water content", "kg kg-1", ""),
        247 => ("ciwc", "Specific cloud ice water content", "kg kg-1", ""),
        248 => ("cc", "Fraction of cloud cover", "1", ""),
        _ => return None,
    })
}

/// ECMWF's GRIB1 table 140 (waves).
fn ecmwf140(number: u8) -> Option<Param> {
    Some(match number {
        226 => ("wstar", "Free convective velocity over the oceans", "m s-1", ""),
        229 => {
            ("swh", "Significant height of combined wind waves and swell", "m", "sea_surface_wave_significant_height")
        }
        230 => ("mwd", "Mean wave direction", "degree", "sea_surface_wave_from_direction"),
        231 => ("pp1d", "Peak wave period", "s", ""),
        232 => ("mwp", "Mean wave period", "s", ""),
        234 => ("shww", "Significant height of wind waves", "m", "sea_surface_wind_wave_significant_height"),
        235 => ("mdww", "Mean direction of wind waves", "degree", ""),
        236 => ("mpww", "Mean period of wind waves", "s", ""),
        237 => ("shts", "Significant height of total swell", "m", "sea_surface_swell_wave_significant_height"),
        238 => ("mdts", "Mean direction of total swell", "degree", ""),
        239 => ("mpts", "Mean period of total swell", "s", ""),
        _ => return None,
    })
}

/// WMO's GRIB1 table 2 (versions 1 to 3), numbers 1 to 127.
fn wmo1(number: u8) -> Option<Param> {
    let (d, c, n) = match number {
        1 => (0, 3, 0),
        2 => (0, 3, 1),
        6 => (0, 3, 4),
        7 => (0, 3, 5),
        11 => (0, 0, 0),
        12 => (0, 0, 1),
        13 => (0, 0, 2),
        15 => (0, 0, 4),
        16 => (0, 0, 5),
        17 => (0, 0, 6),
        20 => (0, 19, 0),
        31 => (0, 2, 0),
        32 => (0, 2, 1),
        33 => (0, 2, 2),
        34 => (0, 2, 3),
        39 => (0, 2, 8),
        40 => (0, 2, 9),
        41 => (0, 2, 10),
        43 => (0, 2, 12),
        44 => (0, 2, 13),
        47 => (10, 1, 0),
        48 => (10, 1, 1),
        49 => (10, 1, 2),
        50 => (10, 1, 3),
        51 => (0, 1, 0),
        52 => (0, 1, 1),
        53 => (0, 1, 2),
        54 => (0, 1, 3),
        59 => (0, 1, 7),
        61 => (0, 1, 8),
        62 => (0, 1, 9),
        63 => (0, 1, 10),
        65 => (0, 1, 13),
        66 => (0, 1, 11),
        71 => (0, 6, 1),
        72 => (0, 6, 2),
        73 => (0, 6, 3),
        74 => (0, 6, 4),
        75 => (0, 6, 5),
        80 => (10, 3, 0),
        81 => (2, 0, 0),
        82 => (10, 3, 1),
        83 => (2, 0, 1),
        84 => (0, 19, 1),
        85 => (2, 0, 2),
        89 => (0, 3, 10),
        91 => (10, 2, 0),
        92 => (10, 2, 1),
        100 => (10, 0, 3),
        101 => (10, 0, 4),
        102 => (10, 0, 5),
        103 => (10, 0, 6),
        104 => (10, 0, 7),
        105 => (10, 0, 8),
        106 => (10, 0, 9),
        107 => (10, 0, 10),
        108 => (10, 0, 11),
        121 => (0, 0, 10),
        122 => (0, 0, 11),
        _ => return None,
    };
    wmo2(d, c, n)
}

/// GRIB1: originating centre, table version, number.
pub(super) fn grib1(center: u8, table: u8, number: u8) -> Option<Param> {
    match (center, table) {
        (98, 128) => ecmwf128(number),
        (98, 140) => ecmwf140(number),
        (_, 0..=3) if number < 128 => wmo1(number),
        _ => None,
    }
}

/// How the levels of a type are named and measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Surface {
    /// Dimension name, and CF units of its coordinate.
    pub dim: &'static str,
    pub units: &'static str,
    /// Units in a variable's name ("500hPa", "2m").
    pub unit_label: &'static str,
    /// Stored value times this is the value in `units`.
    pub factor: f64,
    /// CF `positive`, or "".
    pub positive: &'static str,
    /// Standard name of the coordinate, or "".
    pub standard_name: &'static str,
    /// Added to the names of variables on it; "" for the plain cases
    /// (surface, mean sea level, whole atmosphere).
    pub suffix: &'static str,
}

/// A type with values that make a coordinate.
const fn axis(
    dim: &'static str,
    units: &'static str,
    unit_label: &'static str,
    factor: f64,
    positive: &'static str,
    standard_name: &'static str,
    suffix: &'static str,
) -> Surface {
    Surface { dim, units, unit_label, factor, positive, standard_name, suffix }
}

/// A single place without values.
const fn place(dim: &'static str, suffix: &'static str) -> Surface {
    axis(dim, "", "", 1.0, "", "", suffix)
}

const PRESSURE: Surface = axis("isobaricInhPa", "hPa", "hPa", 1.0, "down", "air_pressure", "isobaric");
const HEIGHT_GROUND: Surface = axis("heightAboveGround", "m", "m", 1.0, "up", "height", "height");
const HEIGHT_SEA: Surface = axis("heightAboveSea", "m", "m", 1.0, "up", "altitude", "altitude");
const DEPTH_LAND: Surface = axis("depthBelowLand", "m", "m", 1.0, "down", "depth", "soil");
const DEPTH_SEA: Surface = axis("depthBelowSea", "m", "m", 1.0, "down", "depth", "depth");
const SIGMA: Surface = axis("sigma", "1", "", 1.0, "down", "", "sigma");
const HYBRID: Surface = axis("hybrid", "1", "", 1.0, "", "", "hybrid");
const THETA: Surface = axis("theta", "K", "K", 1.0, "up", "", "theta");
const PV: Surface = axis("potentialVorticity", "1e-6 K m2 kg-1 s-1", "pvu", 1.0, "", "", "pv");
const ABOVE_GROUND_PRESSURE: Surface =
    axis("pressureFromGround", "hPa", "hPa", 1.0, "up", "", "pressureFromGround");

/// Level type of either edition; unknown types keep their stored numbers.
pub(super) fn surface(edition: u8, kind: u8) -> Surface {
    let s = |base: Surface, factor: f64| Surface { factor, ..base };
    match (edition, kind) {
        (_, 1) => place("surface", ""),
        (_, 2) => place("cloudBase", "cloudbase"),
        (_, 3) => place("cloudTop", "cloudtop"),
        (_, 4) => place("isothermZero", "0C"),
        (_, 5) => place("adiabaticCondensation", "lcl"),
        (_, 6) => place("maxWind", "maxwind"),
        (_, 7) => place("tropopause", "tropopause"),
        (_, 8) => place("topOfAtmosphere", "toa"),
        (_, 9) => place("seaBottom", "seabottom"),
        (1, 20) => s(axis("isotherm", "K", "K", 1.0, "", "", "isotherm"), 0.01),
        (2, 20) => axis("isotherm", "K", "K", 1.0, "", "", "isotherm"),
        (2, 10) | (_, 200) => place("entireAtmosphere", ""),
        (2, 100) => s(PRESSURE, 0.01),
        (2, 101) | (1, 102) => place("meanSea", ""),
        (2, 102) | (1, 103) => HEIGHT_SEA,
        (2, 103) | (1, 105) => HEIGHT_GROUND,
        (2, 104) => SIGMA,
        (2, 105) | (1, 109 | 110) => HYBRID,
        (2, 106) => DEPTH_LAND,
        (2, 107) | (1, 113 | 114) => THETA,
        (2, 108) => s(ABOVE_GROUND_PRESSURE, 0.01),
        (2, 109) => s(PV, 1e6),
        (2, 160) | (1, 160) => DEPTH_SEA,
        (1, 100) => PRESSURE,
        (1, 101) => s(PRESSURE, 10.0),
        (1, 104) => s(HEIGHT_SEA, 100.0),
        (1, 106) => s(HEIGHT_GROUND, 100.0),
        (1, 107) => s(SIGMA, 1e-4),
        (1, 108) => s(SIGMA, 0.01),
        (1, 111 | 112) => s(DEPTH_LAND, 0.01),
        (1, 115 | 116) => ABOVE_GROUND_PRESSURE,
        (1, 117) => s(PV, 1e-3),
        (_, 204) => place("highestFreezing", "freezing"),
        (_, 211) => place("boundaryLayerCloud", "blcloud"),
        (_, 212) => place("lowCloudBottom", "lowcloudbase"),
        (_, 213) => place("lowCloudTop", "lowcloudtop"),
        (_, 214) => place("lowCloud", "lowcloud"),
        (_, 220) => place("boundaryLayer", "pbl"),
        (_, 222) => place("middleCloudBottom", "midcloudbase"),
        (_, 223) => place("middleCloudTop", "midcloudtop"),
        (_, 224) => place("middleCloud", "midcloud"),
        (_, 232) => place("highCloudBottom", "highcloudbase"),
        (_, 233) => place("highCloudTop", "highcloudtop"),
        (_, 234) => place("highCloud", "highcloud"),
        (_, 242) => place("convectiveCloudBottom", "convcloudbase"),
        (_, 243) => place("convectiveCloudTop", "convcloudtop"),
        (_, 244) => place("convectiveCloud", "convcloud"),
        _ => axis("level", "", "", 1.0, "", "", ""),
    }
}

/// GRIB1 level types whose two bytes are the top and bottom of a layer.
pub(super) fn grib1_layer(kind: u8) -> bool {
    matches!(kind, 101 | 104 | 106 | 108 | 110 | 112 | 114 | 116 | 120 | 121 | 128 | 141)
}

/// Suffix and CF cell method of a statistic over time (code table 4.10).
pub(super) fn statistic(code: u8) -> (String, &'static str) {
    match code {
        0 => ("avg".into(), "time: mean"),
        1 => ("acc".into(), "time: sum"),
        2 => ("max".into(), "time: maximum"),
        3 => ("min".into(), "time: minimum"),
        4 => ("diff".into(), ""),
        5 => ("rms".into(), ""),
        6 => ("std".into(), "time: standard_deviation"),
        n => (format!("stat{n}"), ""),
    }
}
