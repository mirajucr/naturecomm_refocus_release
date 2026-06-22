Place a small public evaluation subset here.

Recommended layout:

```text
sample_eval_data/
├── defocus/
└── focus/
```

This release currently includes a 3-image paired subset:

- `defocus/Zn-based_24HP_under_00.tif`
- `defocus/Zn-based_30nm HP_under_01.tif`
- `defocus/aligned_20k_on_Focus_Fast__q001.png`
- `focus/Zn-based_24HP_focus_00.tif`
- `focus/Zn-based_30nm HP_focus_01.tif`
- `focus/ref_20k_on_Focus_Slow__q003.jpg`

These are paired by order, so run with:

```bash
--pair_mode index
```

Use identical filenames in both folders if you want to run with:

```bash
--pair_mode name
```

If filenames differ but ordering is aligned, use:

```bash
--pair_mode index
```
