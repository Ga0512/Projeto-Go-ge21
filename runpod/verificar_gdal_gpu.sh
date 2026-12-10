#!/bin/bash
# Uso (no WSL, a partir de Models/):
#   ssh root@POD 'bash -s' < ../runpod/verificar_gdal_gpu.sh
set -e
python - <<'PY'
import sys
import numpy as np
from osgeo import gdal
import torch

ds = gdal.GetDriverByName('MEM').Create('', 2, 2, 1, gdal.GDT_Byte)
ds.GetRasterBand(1).WriteArray(np.ones((2, 2), dtype=np.uint8))
print('python', sys.executable)
print('gdal', gdal.VersionInfo(), 'raster', ds.GetRasterBand(1).ReadAsArray().tolist())
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'SEM GPU')
PY
