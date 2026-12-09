import warnings

import anndata as ad
import geopandas as gpd
import numpy as np
import spatialdata as sd
import xarray as xr
from rasterio.features import shapes as rasterio_shapes
from shapely.geometry import shape as shapely_shape
from spatialdata.models import ShapesModel, TableModel
from spatialdata.transformations import get_transformation

## VIASH START
par = {
    "input_prediction": "resources_test/task_spatial_segmentation/mouse_brain_combined/processed_prediction.zarr",
    "input_solution": "resources_test/task_spatial_segmentation/mouse_brain_combined/spatial_solution.zarr",
    "input_scrnaseq_reference": "resources_test/task_spatial_segmentation/mouse_brain_combined/scrnaseq_reference.h5ad",
    "run_rctd": True,
    "output": "output.h5ad",
}
meta = {
    "name": "segtraq",
    "cpus": 1,
}
## VIASH END

import segtraq  # noqa: E402

# The metrics of Extended Data Table 1 of the SegTraQ paper: where SegTraQ stores each one, and
# how it is summarised per method (the mean over cells for per-cell metrics).
METRICS = {
    # coverage
    "segtraq_unassigned_transcripts": ("uns", "perc_unassigned_transcripts"),
    "segtraq_transcripts_per_cell": ("obs", "transcript_count"),
    "segtraq_genes_per_cell": ("obs", "gene_count"),
    # morphology
    "segtraq_nucleus_fraction": ("obs", "nucleus_fraction"),
    "segtraq_nucleus_cell_iou": ("obs", "iou"),
    # expression purity
    "segtraq_marker_balanced_accuracy": ("obs", "marker_balanced_accuracy"),
    "segtraq_contamination_strength": ("obs", "contamination_strength"),
    "segtraq_rctd_contamination": ("obs", "rctd_contamination"),
    "segtraq_border_admixture": ("obs", "border_admixture_score"),
    "segtraq_similarity_top_bottom": ("obs", "similarity_top_bottom"),
    "segtraq_connectedness": ("uns", "connectedness_transferred_cell_type"),
    "segtraq_silhouette_score": ("uns", "silhouette_score_transferred_cell_type"),
}

REF_CELL_TYPE_KEY = "cell_type"
REF_GENE_KEY = "feature_name"
REF_RAW_COUNTS_LAYER = "counts"


def label_image_to_array(label_element):
    if isinstance(label_element, xr.DataTree):
        return label_element["scale0"].image.to_numpy()
    return label_element.to_numpy()


def affine_xy(element):
    """3x3 affine matrix (x, y) from the element's intrinsic coordinates to 'global'."""
    transformation = get_transformation(element, to_coordinate_system="global")
    return transformation.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))


def labels_to_polygons(label_image):
    """One (multi)polygon per label, exactly following the pixel edges (no simplification)."""
    labels = label_image.astype(np.int32, copy=False)
    ids, geometries = [], []
    for geometry, value in rasterio_shapes(labels, mask=labels != 0, connectivity=4):
        ids.append(int(value))
        geometries.append(shapely_shape(geometry))
    gdf = gpd.GeoDataFrame({"nucleus_id": np.asarray(ids, dtype=np.int64)}, geometry=geometries)
    return gdf.dissolve(by="nucleus_id") if gdf["nucleus_id"].duplicated().any() else gdf.set_index("nucleus_id")


def to_frame_of(gdf, from_element, to_element):
    """Move polygons from the intrinsic coordinates of one element to those of another."""
    matrix = np.linalg.inv(affine_xy(to_element)) @ affine_xy(from_element)
    (a, b, xoff), (d, e, yoff) = matrix[0], matrix[1]
    gdf = gdf.copy()
    gdf["geometry"] = gdf.geometry.affine_transform([a, b, d, e, xoff, yoff])
    return gdf


def nucleus_shapes(sdata_solution, points):
    """The nuclei of the dataset, in the coordinates of the transcripts.

    The nuclei are not predicted: the vendor nucleus boundaries of the solution are used, or the
    nucleus label image if the solution has no boundaries.
    """
    if "nucleus_boundaries" in sdata_solution.shapes:
        element = sdata_solution.shapes["nucleus_boundaries"]
        gdf = gpd.GeoDataFrame(geometry=element.geometry.to_numpy())
    else:
        element = sdata_solution["nucleus_labels"]
        gdf = labels_to_polygons(label_image_to_array(element)).reset_index(drop=True)
    gdf.index.name = "nucleus_id"
    return to_frame_of(gdf, element, points)


def summarise(table, where, key):
    if where == "uns":
        return float(np.asarray(table.uns[key])) if key in table.uns else float("nan")
    return float(np.nanmean(table.obs[key].to_numpy(dtype=float))) if key in table.obs else float("nan")


print(">> Reading input files", flush=True)
sdata_pred = sd.read_zarr(par["input_prediction"])
sdata_sol = sd.read_zarr(par["input_solution"])
dataset_id = sdata_sol.tables["table"].uns["dataset_id"]
method_id = sdata_pred.tables["table"].uns["method_id"]
table = sdata_pred.tables["table"]
points = sdata_pred.points["transcripts"]

metric_values = dict.fromkeys(METRICS, float("nan"))

if table.n_obs == 0 or "cell_boundaries" not in sdata_pred.shapes:
    # e.g. the empty_labels control: no cells, so every transcript is unassigned and no
    # per-cell metric exists.
    print(">> The prediction contains no cells", flush=True)
    metric_values["segtraq_unassigned_transcripts"] = 100.0
else:
    print(">> Assembling the SpatialData object for SegTraQ", flush=True)
    cell_boundaries = sdata_pred.shapes["cell_boundaries"]
    # SegTraQ needs the same cell ID type in the transcripts, the shapes and the table.
    table = table.copy()
    table.obs["cell_id"] = table.obs["cell_id"].astype(np.int64)
    table.obs["region"] = "cell_boundaries"
    table.uns.pop("spatialdata_attrs", None)
    table = TableModel.parse(table, region="cell_boundaries", region_key="region", instance_key="cell_id")

    nuclei = nucleus_shapes(sdata_sol, points)
    sdata = sd.SpatialData(
        points={"transcripts": points},
        shapes={
            "cell_boundaries": cell_boundaries,
            "nucleus_boundaries": ShapesModel.parse(
                nuclei, transformations=get_transformation(cell_boundaries, get_all=True)
            ),
        },
        tables={"table": table},
    )

    columns = points.columns
    has_qv = "qv" in columns
    segtraq.settings.n_jobs = int(meta.get("cpus") or 1)
    segtraq.settings.progress = False

    print(">> Initialising SegTraQ and filtering control and low-quality transcripts", flush=True)
    st = segtraq.SegTraQ(
        sdata,
        images_key=None,
        tables_key="table",
        tables_cell_id_key="cell_id",
        tables_area_key=None,
        tables_centroid_x_key=None,
        tables_centroid_y_key=None,
        tables_raw_counts_layer="counts",
        points_key="transcripts",
        points_cell_id_key="cell_id",
        points_qv_key="qv" if has_qv else None,
        points_background_id=0,
        points_x_key="x",
        points_y_key="y",
        points_z_key="z" if "z" in columns else None,
        points_gene_key="feature_name",
        shapes_key="cell_boundaries",
        shapes_cell_id_key="cell_id",
        nucleus_shapes_key="nucleus_boundaries",
        nucleus_shapes_cell_id_key="nucleus_id",
        filter_kwargs=None if has_qv else {"min_qv": None},
    )

    print(">> Running all SegTraQ modules", flush=True)
    adata_ref = ad.read_h5ad(par["input_scrnaseq_reference"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        st.run_all(
            adata_ref=adata_ref,
            ref_cell_type=REF_CELL_TYPE_KEY,
            ref_gene_key=REF_GENE_KEY,
            ref_raw_counts_layer=REF_RAW_COUNTS_LAYER,
            supervised_kwargs={"run_rctd": par["run_rctd"]},
        )
    for warning in caught:
        message = str(warning.message)
        if message.startswith(("Skipping", "Could not run label transfer", "No nucleus shapes")):
            print(f"  WARNING: {message}", flush=True)

    result_table = st.sdata.tables["table"]
    metric_values = {
        metric_id: summarise(result_table, where, key) for metric_id, (where, key) in METRICS.items()
    }

for metric_id, value in metric_values.items():
    print(f"  {metric_id} = {value:.4g}", flush=True)

print(">> Writing output", flush=True)
output = ad.AnnData(
    uns={
        "dataset_id": dataset_id,
        "normalization_id": "counts",
        "method_id": method_id,
        "metric_ids": list(metric_values),
        "metric_values": list(metric_values.values()),
    }
)
output.write_h5ad(par["output"], compression="gzip")
