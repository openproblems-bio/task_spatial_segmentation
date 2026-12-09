import geopandas as gpd
import numpy as np
import xarray as xr
import anndata as ad
import pandas as pd
import spatialdata as sd
import scanpy as sc
from rasterio.features import shapes as rasterio_shapes
from shapely.geometry import shape as shapely_shape
from spatialdata.models import PointsModel, ShapesModel
from spatialdata.transformations import get_transformation

## VIASH START
par = {
    'input_prediction': 'resources_test/task_spatial_segmentation/mouse_brain_combined/prediction.zarr',
    'input_spatial_unlabelled': 'resources_test/task_spatial_segmentation/mouse_brain_combined/spatial_unlabelled.zarr',
    'min_assignment_agreement': 0.5,
    'output': 'output.zarr'
}
## VIASH END

# Columns of the unlabelled transcripts that are kept in the processed prediction.
# The vendor `cell_id` prior is dropped: `cell_id` is replaced by the predicted assignment.
TRANSCRIPT_COLUMNS = ["x", "y", "z", "feature_name", "transcript_id", "qv"]


def label_image_to_array(label_element):
    if isinstance(label_element, xr.DataTree):
        return label_element["scale0"].image.to_numpy()
    return label_element.to_numpy()


def affine_xy(element):
    """3x3 affine matrix (x, y) from the element's intrinsic coordinates to 'global'."""
    transformation = get_transformation(element, to_coordinate_system="global")
    return transformation.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))


def labels_to_polygons(label_image):
    """One (multi)polygon per label, in pixel coordinates, exactly following the pixel edges.

    rasterio traces pixel edges, so a transcript at (x, y) lies inside the polygon of the label
    at label_image[int(y), int(x)]: the shapes agree with the label lookup below. No
    simplification is applied (see scverse/spatialdata#1301).
    """
    if label_image.max() > np.iinfo(np.int32).max:
        raise ValueError("Label IDs larger than 2**31 - 1 are not supported.")
    labels = label_image.astype(np.int32, copy=False)
    ids, geometries = [], []
    for geometry, value in rasterio_shapes(labels, mask=labels != 0, connectivity=4):
        ids.append(int(value))
        geometries.append(shapely_shape(geometry))
    gdf = gpd.GeoDataFrame({"cell_id": np.asarray(ids, dtype=np.int64)}, geometry=geometries)
    # Cells split into several pieces become one MultiPolygon, so there is one row per cell.
    if gdf["cell_id"].duplicated().any():
        gdf = gdf.dissolve(by="cell_id")
    else:
        gdf = gdf.set_index("cell_id")
    return gdf


print(">> Reading input files", flush=True)
sdata_pred = sd.read_zarr(par["input_prediction"])
sdata_sp = sd.read_zarr(par["input_spatial_unlabelled"])

dataset_id = sdata_sp.tables["table"].uns["dataset_id"]
method_id = sdata_pred.tables["table"].uns["method_id"]
segmentation = sdata_pred["segmentation"]
label_image = label_image_to_array(segmentation)
points = sdata_sp["transcripts"]

print(">> Assigning transcripts to cells via label image lookup", flush=True)
# Transcripts in the intrinsic (pixel) coordinates of the segmentation
transcripts = sd.transform(points, to_coordinate_system="global")
to_pixels = get_transformation(segmentation, get_all=True)["global"].inverse()
transcripts = sd.transform(transcripts, to_pixels, "global")
y_coords = transcripts.y.compute().to_numpy(dtype=np.int64)
x_coords = transcripts.x.compute().to_numpy(dtype=np.int64)
# Clip coordinates to valid label image bounds
y_coords = np.clip(y_coords, 0, label_image.shape[0] - 1)
x_coords = np.clip(x_coords, 0, label_image.shape[1] - 1)
lookup_cell_ids = label_image[y_coords, x_coords].astype(np.int64)

print(">> Reading the transcripts of the unlabelled dataset", flush=True)
transcript_df = points.compute()
transcript_df = transcript_df[[c for c in TRANSCRIPT_COLUMNS if c in transcript_df.columns]].reset_index(drop=True)
cell_ids = lookup_cell_ids
assignment_source = "label_lookup"

# Methods that assign transcripts themselves (e.g. Baysor, Proseg) can return that assignment as
# `points['transcripts']` with `transcript_id` and `cell_id` (0 = unassigned). It replaces the
# label lookup if its cell IDs refer to the labels of the segmentation.
if "transcripts" in sdata_pred.points:
    pred_points = sdata_pred.points["transcripts"]
    if {"transcript_id", "cell_id"}.issubset(pred_points.columns):
        print(">> Reading the transcript assignment of the method", flush=True)
        method_assignment = pred_points[["transcript_id", "cell_id"]].compute()
        method_assignment = method_assignment.drop_duplicates("transcript_id").set_index("transcript_id")["cell_id"]
        method_cell_ids = (
            pd.to_numeric(transcript_df["transcript_id"].map(method_assignment), errors="coerce")
            .fillna(0)
            .astype(np.int64)
            .to_numpy()
        )
        assigned = method_cell_ids != 0
        n_assigned = int(assigned.sum())
        agreement = float(np.mean(method_cell_ids[assigned] == lookup_cell_ids[assigned])) if n_assigned else 0.0
        print(
            f"  {n_assigned} of {len(method_cell_ids)} transcripts assigned by the method; "
            f"{agreement:.1%} of them lie in the label of their cell",
            flush=True,
        )
        if n_assigned and agreement >= par["min_assignment_agreement"]:
            cell_ids = method_cell_ids
            assignment_source = "method"
        else:
            print(
                "  WARNING: the cell IDs of the method's transcript assignment do not match the labels "
                f"of its segmentation (agreement < {par['min_assignment_agreement']:.0%}). "
                "Falling back to the label lookup.",
                flush=True,
            )
    else:
        print(
            "  WARNING: points['transcripts'] of the prediction has no 'transcript_id' and 'cell_id' "
            "columns. Using the label lookup.",
            flush=True,
        )

print(">> Converting the segmentation to cell boundaries", flush=True)
cell_shapes = labels_to_polygons(label_image)
# Express the polygons in the intrinsic coordinates of the transcripts (e.g. µm for Xenium),
# so that the transcripts and the shapes share coordinates and transformations.
pixels_to_points = np.linalg.inv(affine_xy(points)) @ affine_xy(segmentation)
(a, b, xoff), (d, e, yoff) = pixels_to_points[0], pixels_to_points[1]
cell_shapes["geometry"] = cell_shapes.geometry.affine_transform([a, b, d, e, xoff, yoff])

# Transcripts, shapes and table must describe the same cells: a transcript assigned to a cell
# without any pixels in the segmentation (e.g. lost when rasterising) becomes unassigned.
without_shape = (cell_ids != 0) & ~np.isin(cell_ids, cell_shapes.index.to_numpy())
if without_shape.any():
    print(
        f"  {int(without_shape.sum())} transcripts are assigned to "
        f"{len(np.unique(cell_ids[without_shape]))} cells that have no pixels in the segmentation; "
        "they are set to unassigned",
        flush=True,
    )
    cell_ids = np.where(without_shape, 0, cell_ids)
transcript_df["cell_id"] = cell_ids

print(">> Building cell x gene count matrix", flush=True)
assigned_df = transcript_df.loc[transcript_df["cell_id"] != 0, ["cell_id", "feature_name"]]
count_matrix = (
    assigned_df.groupby(["cell_id", "feature_name"], observed=True)
    .size()
    .unstack(fill_value=0)
)

# The cell IDs keep the dtype of the label image: spatialdata requires the instance key of a
# table to have the same dtype as the labels it annotates.
obs = pd.DataFrame(
    {
        "cell_id": count_matrix.index.to_numpy().astype(label_image.dtype),
        "region": pd.Categorical(["segmentation"] * len(count_matrix)),
    },
    index=count_matrix.index.astype(str).rename(None),
)
var =pd.DataFrame(index=count_matrix.columns.astype(str))
var.index.name = "feature_name"
var["feature_name"] = var.index
if "var" in dir(sdata_sp.tables["table"]) and "feature_id" in sdata_sp.tables["table"].var.columns:
    id_map = sdata_sp.tables["table"].var["feature_id"]
    var["feature_id"] = var.index.map(id_map)

table = ad.AnnData(X=count_matrix.values.astype(np.float32), obs=obs, var=var)
table.layers["counts"] = table.X.copy()

print(">> Normalizing counts", flush=True)
sc.pp.normalize_total(table, target_sum=1e4)
table.layers["normalized"] = table.X.copy()

sc.pp.log1p(table)
table.layers["normalized_log"] = table.X.copy()

sc.pp.scale(table)
table.layers["normalized_log_scaled"] = table.X.copy()

print(">> Computing highly variable genes", flush=True)
if table.n_vars == 0 or table.n_obs == 0:
    # No cells detected (e.g. empty_labels negative control); mark all vars as non-HVG
    table.var["hvg"] = False
else:
    # Reset X to counts for HVG computation
    table.X = table.layers["counts"].copy()
    try:
        sc.pp.highly_variable_genes(table, flavor="seurat_v3", layer="counts", n_top_genes=min(3000, table.n_vars))
    except ValueError:
        # seurat_v3 loess fitting can fail on small datasets; fall back to seurat flavor
        sc.pp.normalize_total(table, target_sum=1e4)
        sc.pp.log1p(table)
        sc.pp.highly_variable_genes(table, flavor="seurat", n_top_genes=min(3000, table.n_vars))
    table.var.rename(columns={"highly_variable": "hvg"}, inplace=True)

table.uns["dataset_id"] = dataset_id
table.uns["method_id"] = method_id
table.uns["transcript_assignment"] = assignment_source
table.uns["spatialdata_attrs"] = {
    "instance_key": "cell_id",
    # Derive regions from actual obs to handle the empty-table case (e.g. empty_labels
    # negative control) where no cells were detected and obs has 0 rows.
    "region": list(table.obs["region"].unique()),
    "region_key": "region",
}

print(">> Writing output", flush=True)
points_transformations = get_transformation(points, get_all=True)
coordinates = {"x": "x", "y": "y"}
if "z" in transcript_df.columns:
    coordinates["z"] = "z"
transcripts_out = PointsModel.parse(
    transcript_df,
    coordinates=coordinates,
    transformations=points_transformations,
)
# The transformations of the transcripts are (x, y, z); the 2D shapes get the (x, y) part.
shapes_transformations = {
    name: sd.transformations.Affine(
        transformation.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")),
        input_axes=("x", "y"),
        output_axes=("x", "y"),
    )
    for name, transformation in points_transformations.items()
}
output_shapes = {}
if len(cell_shapes):
    # spatialdata cannot store an empty shapes element: without cells (e.g. the empty_labels
    # control), cell_boundaries is left out.
    output_shapes["cell_boundaries"] = ShapesModel.parse(cell_shapes, transformations=shapes_transformations)

output = sd.SpatialData(
    labels={"segmentation": segmentation},
    points={"transcripts": transcripts_out},
    shapes=output_shapes,
    tables={"table": table},
)
output.write(par["output"], overwrite=True)
