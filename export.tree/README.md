# MNI unbiased nonlinear infant atlases, birth to 4.5 years

Unbiased averages of the T1-weighted, T2-weighted and PD-weighted MRI scans of infants and young
children, one for each of 11 age ranges from birth to 4.5 years, built at the Montreal
Neurological Institute (MNI) by Fonov et al. (2009) from the NIH MRI study of normal brain
development (Evans et al., 2006; Almli et al., 2007). The MNI distributes them as the atlases of
the study's Objective 2 (https://nist.mni.mcgill.ca/infant-atlases-0-4-5-years/). Their sister
atlases, for 4.5 to 18.5 years, are MNIPediatricAsym in TemplateFlow.
Each age range is a cohort of this template, with its own folder (`cohort-<N>/`).

## Participants

The MNI states that the atlases "were created using 317 scans from 108 children enrolled in the
NIH-funded MRI study of normal brain development". That study recruited a demographically balanced
sample with strict exclusion criteria and scanned it with one protocol at six pediatric study
centres (Evans et al., 2006). Its Objective 2 covers birth to 4 years and 5 months; Almli et al.
(2007) report its first 75 participants scanned during natural sleep, without sedation, most of
them several times. The MNI does not give the sex, scanners or sequences of these scans.

The histories recorded in the MNI's brain masks list the scans of each age range: 24 to 40 per
range, 344 scans of 118 children in all, each child at most once per range. These counts do not
match the MNI's totals, and the files do not record whether the T1w, T2w and PD averages used the
same scans.

| Cohort | Ages (months) | MNI files |
|---|---|---|
| 1 | 0 to 2 | `nihpd_asym_00-02_*` |
| 2 | 2 to 5 | `nihpd_asym_02-05_*` |
| 3 | 5 to 8 | `nihpd_asym_05-08_*` |
| 4 | 8 to 11 | `nihpd_asym_08-11_*` |
| 5 | 11 to 14 | `nihpd_asym_11-14_*` |
| 6 | 14 to 17 | `nihpd_asym_14-17_*` |
| 7 | 17 to 21 | `nihpd_asym_17-21_*` |
| 8 | 21 to 27 | `nihpd_asym_21-27_*` |
| 9 | 27 to 33 | `nihpd_asym_27-33_*` |
| 10 | 33 to 44 | `nihpd_asym_33-44_*` |
| 11 | 44 to 60 | `nihpd_asym_44-60_*` |

The MNI's file names give the ranges without a unit; months is the reading that fits birth to
4.5 years. The last range is named 44-60, although Objective 2 ends at 4 years and 5 months.

## Methods

The MNI describes the method only briefly: the averages are "unbiased", and for each age range it
distributes "an average T1w, T2w, PDw maps normalized between 0 and 100" and "a binary brain mask".
Fonov et al. (2011) describe the iterative nonlinear averaging of the sister atlases; no source
states that the infant atlases were built the same way, although the histories recorded in the
MNI's files place the 2008 averages and the brain masks of the scans in folders named `20`, the
number of iterations of that method. Each brain mask is the average of the brain masks of the
scans, thresholded at 0.5 (October 2008), then resampled in May 2009 with a transform of its age
range that the MNI does not distribute.

The MNI states that these atlases are smaller than the MNI-152 template and in a coordinate
system of their own. It gives a scaling to MNI-152 space: 1.21988 along x, 1.23510 along y and
1.28654 along z (the file `nihpd_asym_44-60_tal.xfm` of its distribution).

### Transforms from MNI152NLin6Asym

Each cohort folder holds a transform from MNI152NLin6Asym (`from-MNI152NLin6Asym_mode-image_xfm.h5`,
an ITK composite of an affine and a displacement field), made for the multi-step registration of
NiBabies (nipreps/nibabies#415), which reaches MNI152NLin6Asym through the cohort's template.
They were computed with ANTs (Avants et al., 2008) through niworkflows
(`scripts/mni152nlin6asym-to-mniinfant.py`, which registers the T1w averages of each cohort and
of MNI152NLin6Asym by default), and Mathias Goncalves shared them, with that script, in his OSF
project https://osf.io/y763j/ in December 2024.
The masks used for those registrations are not recorded. MNI152NLin6Asym holds the transforms in
the other direction.

## Files

The `res-1` files come from the MNI's NIfTI distribution (`nihpd_obj2_asym_nifti.zip`).
`scripts/sanitize.py` stored the T1w, T2w and PD averages as int16 with a scaling slope and an
intercept, so they read as the MNI's values within 0.0008, and the brain masks as uint8 with the
MNI's voxels.
The MNI distributes 1 mm averages only. The `res-2` averages, at 2 mm, are cubic B-spline
interpolations of the MNI's values at the centres of the 2 mm voxels, which fall halfway between
those of the 1 mm grid (`scripts/resample_res2.py`). Values below 0 are set to 0, and the spline
overshoots next to sharp edges, so their maxima reach 116 on the MNI's 0 to 100 scale. The
`res-2` brain masks are the `res-1` masks resampled by nearest neighbour, with a tool that was not
recorded.
All images carry NIfTI sform and qform codes 5 (template), not 4 (MNI152), since their
coordinates are not those of MNI-152.

| Files (in `cohort-<N>/`) | Content |
|---|---|
| `res-1` `T1w`, `T2w`, `PD` | The averages of the age range, at 1 mm (195 × 233 × 159 voxels) |
| `res-1` `desc-brain_mask` | Brain mask |
| `res-2` `T1w`, `T2w`, `PD`, `desc-brain_mask` | The same at 2 mm (98 × 117 × 80 voxels), made by TemplateFlow |
| `from-MNI152NLin6Asym_mode-image_xfm.h5` | Transform from MNI152NLin6Asym (above) |

## License

The template is distributed under the MNI's copyright notice (`LicenseRef-HPND-MNI`, in `LICENSE`),
as the MNI's page of these atlases gives it.

## References

- Almli CR, Rivkin MJ, McKinstry RC, Brain Development Cooperative Group (2007). The NIH MRI study
  of normal brain development (Objective-2): newborns, infants, toddlers, and preschoolers.
  NeuroImage 35(1):308-325. https://doi.org/10.1016/j.neuroimage.2006.08.058
- Avants BB, Epstein CL, Grossman M, Gee JC (2008). Symmetric diffeomorphic image registration with
  cross-correlation: evaluating automated labeling of elderly and neurodegenerative brain.
  Med Image Anal 12(1):26-41. https://doi.org/10.1016/j.media.2007.06.004
- Evans AC, Brain Development Cooperative Group (2006). The NIH MRI study of normal brain
  development. NeuroImage 30(1):184-202. https://doi.org/10.1016/j.neuroimage.2005.09.068
- Fonov VS, Evans AC, McKinstry RC, Almli CR, Collins DL (2009). Unbiased nonlinear average
  age-appropriate brain templates from birth to adulthood. NeuroImage 47(S1):S102.
  https://doi.org/10.1016/S1053-8119(09)70884-5
- Fonov V, Evans AC, Botteron K, Almli CR, McKinstry RC, Collins DL (2011). Unbiased average
  age-appropriate atlases for pediatric studies. NeuroImage 54(1):313-327.
  https://doi.org/10.1016/j.neuroimage.2010.07.033
