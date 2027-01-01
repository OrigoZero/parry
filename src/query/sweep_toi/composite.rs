//! Sweep time-of-impact against composite shapes (meshes, polylines, heightfields,
//! voxels, compounds): the composite is assumed stationary, its acceleration structure is queried
//! with the swept bounds of the moving shape, and each candidate element runs the convex
//! TOI with a fallback sphere when the element reports an initial overlap.

use super::sweep::Sweep;
use super::sweep_toi::{sweep_time_of_impact, SweepToiOutput, SweepToiStatus};
use super::toi_proxy::ToiProxy;
use crate::bounding_volume::BoundingVolume;
use crate::math::{Pose, Real, Vector, VectorExt, DIM};
use crate::shape::{Shape, TypedShape, VoxelData, VoxelType, Voxels};

#[cfg(feature = "dim2")]
use crate::shape::{PolylineFlags, Segment};
#[cfg(feature = "dim3")]
use crate::query::contact_manifolds::NormalConstraints;
#[cfg(feature = "dim3")]
use crate::shape::{TriMeshFlags, Triangle, TrianglePseudoNormals};

/// Fraction of the fast shape’s minimum extent used for the initial-overlap fallback sphere.
pub const CORE_FRACTION: Real = 0.25;

/// How far, as one minus the cosine of the angle between them, a hit's normal may lie from the
/// normal its element's normal cone gives it and still count as inside the cone.
const INTERNAL_EDGE_ANGLE_TOLERANCE: Real = 1.0e-4;

/// Parameters describing the fast (moving) shape for a composite TOI query.
#[derive(Copy, Clone)]
pub struct SweepCompositeFastShape<'a, 'b> {
    /// Point-cloud proxy of the moving shape.
    pub proxy: &'a ToiProxy<'b>,
    /// Sweep of the moving shape.
    pub sweep: &'a Sweep,
    /// Centroid of the moving shape in its local frame.
    pub local_centroid: Vector,
    /// Smallest extent (inner radius) of the moving shape, used for fallback spheres and
    /// one-sided early-outs.
    pub min_extent: Real,
}

struct CompositeToiContext<'a, 'b> {
    fast: SweepCompositeFastShape<'a, 'b>,
    // Pose of the composite, whose local frame the element normal constraints are stated in.
    composite_pose: Pose,
    // Centroid of the moving shape at the sweep endpoints, in the composite’s local frame.
    local_centroid1: Vector,
    local_centroid2: Vector,
    fallback_radius: Real,
    one_sided: bool,
    #[cfg_attr(feature = "dim2", allow(dead_code))]
    target_is_sensor: bool,
    linear_slop: Real,
    max_fraction: Real,
    best: Option<SweepToiOutput>,
}

impl CompositeToiContext<'_, '_> {
    /// Runs the convex TOI of the moving shape against one composite element and keeps the
    /// earliest hit, with a fallback-sphere retry on initial overlap.
    fn toi_against_element(&mut self, element_proxy: &ToiProxy, element_sweep: &Sweep) {
        if let Some(output) = self.element_hit(element_proxy, element_sweep) {
            self.max_fraction = output.fraction;
            self.best = Some(output);
        }
    }

    /// Like [`Self::toi_against_element`], for a triangle whose neighbours' surface its
    /// `constraints` (its pseudo-normals) state: a hit on an edge or vertex the triangle shares
    /// with that surface, met along a normal outside the triangle's normal cone, is passed over
    /// when the moving shape comes no nearer, along the normal the cone gives it, than it
    /// started. Such a hit is the internal edge of a surface the shape already rests or slides
    /// on, the contact the same constraints correct; the search goes on past it, so a real
    /// obstacle later in the sweep still stops the shape.
    #[cfg(feature = "dim3")]
    fn toi_against_triangle(
        &mut self,
        triangle: &Triangle,
        constraints: Option<TrianglePseudoNormals>,
        element_sweep: &Sweep,
    ) {
        let proxy = ToiProxy::from_array([triangle.a, triangle.b, triangle.c], 0.0);
        let Some(output) = self.element_hit(&proxy, element_sweep) else {
            return;
        };
        if let Some(constraints) = constraints {
            if self.is_internal_edge_hit(&constraints, &output) {
                return;
            }
        }
        self.max_fraction = output.fraction;
        self.best = Some(output);
    }

    /// Whether `output`, a hit on a triangle, is met along a normal outside the triangle's
    /// normal cone while the moving shape comes no nearer along the normal the cone gives it.
    #[cfg(feature = "dim3")]
    fn is_internal_edge_hit(
        &self,
        constraints: &TrianglePseudoNormals,
        output: &SweepToiOutput,
    ) -> bool {
        let local_normal = self.composite_pose.rotation.inverse() * output.normal;
        let Some(local_normal) = local_normal.try_normalize() else {
            return false;
        };
        let Some(corrected) = constraints.project_local_normal(local_normal) else {
            return false;
        };
        let Some(corrected) = corrected.try_normalize() else {
            return false;
        };
        self.comes_no_nearer(local_normal, corrected, output)
    }

    /// Like [`Self::toi_against_element`], for a voxel whose filled neighbours continue its
    /// surface: a hit whose normal leans over a face a neighbour covers is met along the edge
    /// the two share, and is passed over as [`Self::toi_against_triangle`] does.
    fn toi_against_voxel(&mut self, voxels: &Voxels, voxel: &VoxelData, element_sweep: &Sweep) {
        let aabb = voxels.voxel_aabb(voxel.grid_coords);
        let proxy = ToiProxy::from_array(aabb.vertices(), 0.0);
        let Some(output) = self.element_hit(&proxy, element_sweep) else {
            return;
        };
        let local_normal = self.composite_pose.rotation.inverse() * output.normal;
        if let Some(local_normal) = local_normal.try_normalize() {
            let mut corrected = local_normal;
            for axis in 0..DIM {
                if voxel.state.is_face_covered(axis, corrected.vget(axis) > 0.0) {
                    corrected.vset(axis, 0.0);
                }
            }
            let inside = match corrected.try_normalize() {
                Some(corrected) => self.comes_no_nearer(local_normal, corrected, &output),
                // The voxel's neighbours cover every face the normal leans over.
                None => true,
            };
            if inside {
                return;
            }
        }
        self.max_fraction = output.fraction;
        self.best = Some(output);
    }

    /// Whether `corrected` lies apart from the hit's `local_normal`, and the moving shape's
    /// centroid at the hit stands, along `corrected`, within a linear slop of where it started
    /// or farther.
    fn comes_no_nearer(
        &self,
        local_normal: Vector,
        corrected: Vector,
        output: &SweepToiOutput,
    ) -> bool {
        if corrected.dot(local_normal) >= 1.0 - INTERNAL_EDGE_ANGLE_TOLERANCE {
            return false;
        }
        let centroid_at_hit = self.composite_pose.inverse_transform_point(
            self.fast
                .sweep
                .transform_at(output.fraction)
                .transform_point(self.fast.local_centroid),
        );
        corrected.dot(centroid_at_hit - self.local_centroid1) >= -self.linear_slop
    }

    /// The earliest hit of the moving shape on one composite element before `max_fraction`,
    /// with a fallback-sphere retry on initial overlap.
    fn element_hit(&self, element_proxy: &ToiProxy, element_sweep: &Sweep) -> Option<SweepToiOutput> {
        let output = sweep_time_of_impact(
            element_proxy,
            element_sweep,
            self.fast.proxy,
            self.fast.sweep,
            self.max_fraction,
            self.linear_slop,
        );

        if 0.0 < output.fraction && output.fraction < self.max_fraction {
            return Some(output);
        }
        if output.fraction != 0.0 {
            return None;
        }
        // Fallback to the TOI of a small ball around the fast shape centroid.
        #[cfg(feature = "dim2")]
        let radius = self.fallback_radius;
        #[cfg(feature = "dim3")]
        let radius = self.fallback_radius + self.linear_slop;

        let fallback_proxy = ToiProxy::point(self.fast.local_centroid, radius);
        let output = sweep_time_of_impact(
            element_proxy,
            element_sweep,
            &fallback_proxy,
            self.fast.sweep,
            self.max_fraction,
            self.linear_slop,
        );
        (0.0 < output.fraction && output.fraction < self.max_fraction).then_some(output)
    }

    /// One-sided early-out for a 2D chain segment.
    /// Returns `true` when the element can be skipped.
    #[cfg(feature = "dim2")]
    fn one_sided_early_out(&self, segment: &Segment) -> bool {
        if !self.one_sided {
            return false;
        }

        let e = segment.b - segment.a;
        let length = e.length();
        if length <= self.linear_slop {
            return false;
        }
        let e = e / length;

        let separation1 = (self.local_centroid1 - segment.a).perp_dot(e);
        let separation2 = (self.local_centroid2 - segment.a).perp_dot(e);
        let core_distance = CORE_FRACTION * self.fast.min_extent;

        separation1 < 0.0
            || (separation1 - separation2 < core_distance && separation2 > core_distance)
    }

    /// One-sided early-out for a 3D triangle.
    /// Returns `true` when the element can be skipped.
    #[cfg(feature = "dim3")]
    fn one_sided_early_out(&self, triangle: &Triangle) -> bool {
        if !self.one_sided {
            return false;
        }

        let n = (triangle.b - triangle.a)
            .cross(triangle.c - triangle.a)
            .normalize_or_zero();
        let offset1 = n.dot(self.local_centroid1 - triangle.a);
        let offset2 = n.dot(self.local_centroid2 - triangle.a);

        if offset1 < 0.0 {
            // Started behind.
            return true;
        }

        if !self.target_is_sensor
            && offset1 - offset2 < self.fallback_radius
            && offset2 > self.fallback_radius
        {
            // Finished in front.
            return true;
        }

        false
    }
}

/// Computes the time of impact between a stationary composite shape and a moving convex
/// shape.
///
/// Returns `None` if `composite` is not a supported composite shape (triangle mesh,
/// polyline, heightfield, voxels, or compound). When supported but nothing is hit, the returned
/// output has status [`SweepToiStatus::Separated`] and `fraction == max_fraction`.
///
/// `one_sided` enables the “started behind / finished in front” early-outs; it
/// should only be set for composites whose elements have meaningful outward normals
/// (oriented polylines, oriented meshes, heightfields).
#[allow(clippy::too_many_arguments)]
pub fn sweep_time_of_impact_composite(
    composite: &dyn Shape,
    composite_pose: &Pose,
    fast: SweepCompositeFastShape,
    one_sided: bool,
    target_is_sensor: bool,
    max_fraction: Real,
    linear_slop: Real,
) -> Option<SweepToiOutput> {
    let typed = composite.as_typed_shape();

    // Fallback sphere radius (2D: core circle; 3D: mesh/compound fallback spheres).
    #[cfg(feature = "dim2")]
    let fallback_radius = CORE_FRACTION * fast.min_extent;
    #[cfg(feature = "dim3")]
    let fallback_radius = match typed {
        TypedShape::Compound(_) => (0.75 * fast.min_extent).max(4.0 * linear_slop),
        _ => (0.5 * fast.min_extent).max(linear_slop),
    };

    // Swept bounds of the fast shape, in the composite’s local frame.
    let start_aabb = fast.proxy.compute_aabb(&fast.sweep.transform_at(0.0));
    let end_aabb = fast
        .proxy
        .compute_aabb(&fast.sweep.transform_at(max_fraction));
    let local_aabb = start_aabb
        .merged(&end_aabb)
        .transform_by(&composite_pose.inverse());

    // Centroid of the fast shape at the sweep endpoints, in the composite’s local frame.
    let centroid_world1 = fast
        .sweep
        .transform_at(0.0)
        .transform_point(fast.local_centroid);
    let centroid_world2 = fast
        .sweep
        .final_transform()
        .transform_point(fast.local_centroid);

    let mut context = CompositeToiContext {
        fast,
        composite_pose: *composite_pose,
        local_centroid1: composite_pose.inverse_transform_point(centroid_world1),
        local_centroid2: composite_pose.inverse_transform_point(centroid_world2),
        fallback_radius,
        one_sided,
        target_is_sensor,
        linear_slop,
        max_fraction,
        best: None,
    };

    // The composite is stationary: every element sweep is degenerate at the composite pose
    // (composed with the child pose for compounds).
    let composite_sweep = Sweep::constant(composite_pose, Vector::ZERO);

    match typed {
        #[cfg(feature = "dim3")]
        TypedShape::TriMesh(mesh) => {
            let one_sided_mesh = mesh.flags().contains(TriMeshFlags::ORIENTED);
            context.one_sided = one_sided || one_sided_mesh;
            for tri_id in mesh.bvh().intersect_aabb(&local_aabb) {
                let triangle = mesh.triangle(tri_id);
                if context.one_sided_early_out(&triangle) {
                    continue;
                }
                let constraints = mesh.triangle_normal_constraints(tri_id);
                context.toi_against_triangle(&triangle, constraints, &composite_sweep);
            }
        }
        #[cfg(feature = "dim2")]
        TypedShape::TriMesh(mesh) => {
            for tri_id in mesh.bvh().intersect_aabb(&local_aabb) {
                let triangle = mesh.triangle(tri_id);
                let proxy = ToiProxy::from_array([triangle.a, triangle.b, triangle.c], 0.0);
                context.toi_against_element(&proxy, &composite_sweep);
            }
        }
        TypedShape::Polyline(polyline) => {
            #[cfg(feature = "dim2")]
            {
                let oriented = polyline.flags().contains(PolylineFlags::ORIENTED);
                context.one_sided = one_sided || oriented;
            }
            for seg_id in polyline.bvh().intersect_aabb(&local_aabb) {
                let segment = polyline.segment(seg_id);
                #[cfg(feature = "dim2")]
                if context.one_sided_early_out(&segment) {
                    continue;
                }
                let proxy = ToiProxy::from_array([segment.a, segment.b], 0.0);
                context.toi_against_element(&proxy, &composite_sweep);
            }
        }
        TypedShape::HeightField(heightfield) => {
            #[cfg(feature = "dim2")]
            heightfield.map_elements_in_local_aabb(&local_aabb, &mut |_, segment| {
                if !context.one_sided_early_out(segment) {
                    let proxy = ToiProxy::from_array([segment.a, segment.b], 0.0);
                    context.toi_against_element(&proxy, &composite_sweep);
                }
            });
            #[cfg(feature = "dim3")]
            heightfield.map_elements_in_local_aabb(&local_aabb, &mut |id, triangle| {
                if !context.one_sided_early_out(triangle) {
                    let constraints = heightfield.triangle_normal_constraints(id);
                    context.toi_against_triangle(triangle, constraints, &composite_sweep);
                }
            });
        }
        TypedShape::Voxels(voxels) => {
            let in_reach = voxels.voxels_intersecting_local_aabb(&local_aabb);
            for voxel in in_reach.filter(|v| v.state.voxel_type() != VoxelType::Interior) {
                context.toi_against_voxel(voxels, &voxel, &composite_sweep);
            }
        }
        TypedShape::Compound(compound) => {
            for child_id in compound.bvh().intersect_aabb(&local_aabb) {
                let (child_pose, child_shape) = &compound.shapes()[child_id as usize];
                let child_world_pose = *composite_pose * *child_pose;
                if let Some(child_proxy) = ToiProxy::from_shape(child_shape.as_ref()) {
                    let child_sweep = Sweep::constant(&child_world_pose, Vector::ZERO);
                    context.toi_against_element(&child_proxy, &child_sweep);
                } else if let Some(hit) = sweep_time_of_impact_composite(
                    child_shape.as_ref(),
                    &child_world_pose,
                    context.fast,
                    context.one_sided,
                    target_is_sensor,
                    context.max_fraction,
                    linear_slop,
                ) {
                    if 0.0 < hit.fraction && hit.fraction < context.max_fraction {
                        context.max_fraction = hit.fraction;
                        context.best = Some(hit);
                    }
                }
                // Children that are neither point-cloud shapes nor composites are skipped.
            }
        }
        _ => return None,
    }

    Some(context.best.unwrap_or(SweepToiOutput {
        status: SweepToiStatus::Separated,
        fraction: max_fraction,
        point: Vector::ZERO,
        normal: Vector::ZERO,
    }))
}
