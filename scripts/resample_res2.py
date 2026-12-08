"""Write a res-2 average of tpl-MNIInfant (T1w, T2w or PD) from the MNI's 1 mm file.

The MNI distributes the NIHPD Objective 2 averages at 1 mm only (nihpd_obj2_asym_nifti.zip).
The res-2 grid has 2 mm voxels whose centres fall halfway between those of the 1 mm grid
(origin shifted by -0.5 mm along each axis), and it covers the same field of view.

This script interpolates the MNI's values at each res-2 voxel centre with a cubic B-spline
(scipy, order 3, 'mirror' boundary) and sets values below 0 to 0: the spline undershoots
next to sharp edges, and the MNI's averages have no negative values. It also overshoots
there, so a res-2 maximum can exceed the 1 mm one (up to about 116 on the MNI's 0 to 100
scale). The result y is stored as round(y / slope) in int16, with scl_slope = max(y) / 32767
and scl_inter 0. The sform and qform carry code 5 (template), as the MNI states that these
averages are in a coordinate system of their own, not MNI-152's.

Usage: python resample_res2.py MNI_FILE OUT_FILE
e.g.   python resample_res2.py nihpd_asym_00-02_t1w.nii \
           cohort-1/tpl-MNIInfant_cohort-1_res-2_T1w.nii.gz
"""

import sys
from pathlib import Path

import nibabel as nb
import numpy as np
from nibabel.processing import resample_from_to

# res-2 voxel (i, j, k) is at 1 mm voxel (2i - 0.5, 2j - 0.5, 2k - 0.5)
HALF = np.array(
    [[2.0, 0, 0, -0.5], [0, 2.0, 0, -0.5], [0, 0, 2.0, -0.5], [0, 0, 0, 1.0]]
)

src, out = sys.argv[1:3]
im = nb.as_closest_canonical(nb.load(src))
x = im.get_fdata(dtype=np.float64)
shape = tuple((n + 1) // 2 for n in x.shape)
affine = im.affine @ HALF
y = resample_from_to(
    nb.Nifti1Image(x, im.affine), (shape, affine), order=3, mode='mirror'
).get_fdata()
y = np.clip(y, 0, None)
slope = y.max() / np.iinfo(np.int16).max
hdr = nb.Nifti1Header()
hdr.set_data_dtype(np.int16)
nii = nb.Nifti1Image(np.round(y / slope).astype(np.int16), affine, hdr)
nii.header.set_slope_inter(slope, 0.0)
nii.header.set_sform(affine, 5)
nii.header.set_qform(affine, 5)
nii.header.set_xyzt_units(xyz='mm')
nii.header['descrip'] = f'cubic B-spline of {Path(src).name} at 2 mm'.encode()[:80]
nii.to_filename(out)
