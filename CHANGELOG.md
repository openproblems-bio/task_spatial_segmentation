# task_spatial_segmentation x.y.z

## BREAKING CHANGES

<!-- * Restructured `src` directory (PR #3). -->

* `process_prediction`: `obs['cell_id']` of the processed prediction is now an integer with the dtype of the label image, instead of a string. spatialdata >= 0.9 refuses a table whose instance key has another dtype than the labels it annotates, both when writing and when reading the file.

## NEW FUNCTIONALITY

* Preserve the vendor `cell_id` on transcripts in `spatial_unlabelled` as an optional segmentation prior, instead of stripping it together with the held-out ground-truth columns. Declared as an optional integer column in `src/api/file_spatial_unlabelled.yaml`.

* Added the `segtraq` metric, which runs all modules of SegTraQ v0.0.9 (`run_all`, one shared label transfer) and reports the metrics of Extended Data Table 1 of the SegTraQ paper as means over cells: coverage (unassigned transcripts, transcripts and genes per cell), morphology (nucleus fraction, nucleus–cell IoU) and expression purity (marker balanced accuracy, contamination strength, RCTD contamination, border admixture, top–bottom similarity, cell-type connectedness and silhouette score).

* Methods can return their own transcript assignment as `points['transcripts']` (`transcript_id` plus a cell ID column) in the prediction. If the column named by `process_prediction`'s `--transcript_cell_id_key` (default `cell_id`) is present, it is used instead of the label lookup; `uns['transcript_assignment']` records which one was used.

* The processed prediction contains all transcripts of the unlabelled dataset with their cell assignment (`points['transcripts']`; the unlabelled dataset's original `cell_id` is kept as `unlabelled_cell_id`) and the cell boundaries traced from the label image (`shapes['cell_boundaries']`), in the coordinates of the transcripts, so that metrics see the same assignment as the count table.

## MAJOR CHANGES

* ...

## MINOR CHANGES

* ...

## BUGFIXES

* ...
