"""Static-feature vocabulary shared by every GEMS-layout source."""

#in both sets, and look reasonable
COLS_REAL = ["DTM20_SL", "DTM20_AS", "DTM20_TRI","DTM20_CI",
 'EU_MOHP_SD_1',
 'EU_MOHP_SD_2',
 'EU_MOHP_SD_3',
  'Elevation',
 'GWN1000_GR',

]

COLS_CAT = [
    'CLC_00','CLC_06','CLC_12','CLC_18','CLC_90',
  'HUEK250_CT',
 'HUEK250_DC',
 'HUEK250_GC',
 'HUEK250_RT',
   #'PreState',
  'HYRAUM_MHD',
 'HYSOG_SG',
]

#in both sets, but obviously wrong
INCORRECT_COLS = ["DTM20_GC", "DTM20_PLC", "DTM20_PRC","DTM20_FA","DTM20_MRI"]
