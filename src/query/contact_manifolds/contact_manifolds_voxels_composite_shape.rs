use crate::bounding_volume::{Aabb, BoundingVolume};
use crate::math::{Pose, Real, Vector};
use crate::query::details::{
    CanonicalVoxelShape, NormalConstraints, VoxelsShapeContactManifoldsWorkspace,
    VoxelsShapeSubDetector,
};
use crate::query::{
    ContactManifold, ContactManifoldsWorkspace, PersistentQueryDispatcher, PointQuery,
    TypedWorkspaceData, WorkspaceData,
};
#[cfg(feature = "dim2")]
use crate::shape::Capsule;
use crate::shape::{CompositeShape, Cuboid, HeightField, Shape, SupportMap, VoxelType, Voxels};
use crate::utils::hashmap::Entry;
use crate::utils::PoseOpt;
use alloc::{boxed::Box, vec::Vec};

impl WorkspaceData for VoxelsShapeContactManifoldsWorkspace<3> {
    fn as_typed_workspace_data(&self) -> TypedWorkspaceData<'_> {
        TypedWorkspaceData::VoxelsCompositeShapeContactManifoldsWorkspace(self)
    }

    fn clone_dyn(&self) -> Box<dyn WorkspaceData> {
        Box::new(self.clone())
    }

    fn heap_memory_size(&self) -> usize {
        self.sub_detectors_heap_memory_size()
    }
}

/// The shape a voxels shape meets part by part.
#[derive(Copy, Clone)]
enum Parts<'a> {
    /// The parts of a composite shape (a compound, a triangle mesh, a polyline).
    Composite(&'a dyn CompositeShape),
    /// The triangles of a heightfield (its segments in 2D).
    HeightField(&'a HeightField),
}

impl<'a> Parts<'a> {
    fn of(shape: &'a dyn Shape) -> Option<Self> {
        if let Some(composite) = shape.as_composite_shape() {
            Some(Self::Composite(composite))
        } else {
            shape.as_heightfield().map(Self::HeightField)
        }
    }

    fn local_aabb(&self) -> Aabb {
        match self {
            Self::Composite(composite) => composite.bvh().root_aabb(),
            Self::HeightField(heightfield) => *heightfield.root_aabb(),
        }
    }

    fn is_deformable(&self) -> bool {
        match self {
            Self::Composite(composite) => composite.is_deformable(),
            Self::HeightField(_) => false,
        }
    }

    /// Calls `f` with every part whose bounding box meets `aabb`: its id, its pose in the shape's
    /// frame (`None` for the identity), its shape and its normal constraints.
    fn for_each_in_aabb(
        &self,
        aabb: &Aabb,
        mut f: impl FnMut(u32, Option<&Pose>, &dyn Shape, Option<&dyn NormalConstraints>),
    ) {
        match self {
            Self::Composite(composite) => {
                for id in composite.bvh().intersect_aabb(aabb) {
                    composite.map_part_at(id, &mut |pose, part, constraints| {
                        f(id, pose, part, constraints)
                    });
                }
            }
            Self::HeightField(heightfield) => {
                heightfield.map_elements_in_local_aabb(aabb, &mut |id, part| {
                    #[cfg(feature = "dim2")]
                    f(id, None, &Capsule::new(part.a, part.b, 0.0), None);
                    #[cfg(feature = "dim3")]
                    {
                        let constraints = heightfield.triangle_normal_constraints(id);
                        let constraints = constraints.as_ref().map(|c| c as &dyn NormalConstraints);
                        f(id, None, part, constraints);
                    }
                });
            }
        }
    }
}

/// Computes the contact manifolds between voxels and a shape made of parts (a composite shape or a
/// heightfield), both represented as a `Shape` trait-object.
pub fn contact_manifolds_voxels_composite_shape_shapes<ManifoldData, ContactData>(
    dispatcher: &dyn PersistentQueryDispatcher<ManifoldData, ContactData>,
    pos12: &Pose,
    shape1: &dyn Shape,
    shape2: &dyn Shape,
    prediction: Real,
    manifolds: &mut Vec<ContactManifold<ManifoldData, ContactData>>,
    workspace: &mut Option<ContactManifoldsWorkspace>,
) where
    ManifoldData: Default + Clone,
    ContactData: Default + Copy,
{
    if let (Some(voxels1), Some(parts2)) = (shape1.as_voxels(), Parts::of(shape2)) {
        contact_manifolds_voxels_parts(
            dispatcher, pos12, voxels1, parts2, prediction, manifolds, workspace, false,
        );
    } else if let (Some(parts1), Some(voxels2)) = (Parts::of(shape1), shape2.as_voxels()) {
        contact_manifolds_voxels_parts(
            dispatcher,
            &pos12.inverse(),
            voxels2,
            parts1,
            prediction,
            manifolds,
            workspace,
            true,
        );
    }
}

/// Computes the contact manifold between voxels and a composite shape.
pub fn contact_manifolds_voxels_composite_shape<ManifoldData, ContactData>(
    dispatcher: &dyn PersistentQueryDispatcher<ManifoldData, ContactData>,
    pos12: &Pose,
    voxels1: &Voxels,
    shape2: &dyn CompositeShape,
    prediction: Real,
    manifolds: &mut Vec<ContactManifold<ManifoldData, ContactData>>,
    workspace: &mut Option<ContactManifoldsWorkspace>,
    flipped: bool,
) where
    ManifoldData: Default + Clone,
    ContactData: Default + Copy,
{
    contact_manifolds_voxels_parts(
        dispatcher,
        pos12,
        voxels1,
        Parts::Composite(shape2),
        prediction,
        manifolds,
        workspace,
        flipped,
    )
}

/// Computes the contact manifolds between voxels and the parts of another shape.
fn contact_manifolds_voxels_parts<ManifoldData, ContactData>(
    dispatcher: &dyn PersistentQueryDispatcher<ManifoldData, ContactData>,
    pos12: &Pose,
    voxels1: &Voxels,
    parts2: Parts,
    prediction: Real,
    manifolds: &mut Vec<ContactManifold<ManifoldData, ContactData>>,
    workspace: &mut Option<ContactManifoldsWorkspace>,
    flipped: bool,
) where
    ManifoldData: Default + Clone,
    ContactData: Default + Copy,
{
    VoxelsShapeContactManifoldsWorkspace::<3>::ensure_exists(workspace);
    let workspace: &mut VoxelsShapeContactManifoldsWorkspace<3> =
        workspace.as_mut().unwrap().0.downcast_mut().unwrap();
    let new_timestamp = !workspace.timestamp;
    workspace.timestamp = new_timestamp;

    // TODO: avoid reallocating the new `manifolds` vec at each step.
    let mut old_manifolds = core::mem::take(manifolds);
    let deformable = parts2.is_deformable();
    let pos21 = pos12.inverse();

    let radius1 = voxels1.voxel_size() / 2.0;
    // A contact point belongs to the voxel whose box, grown by `voxel_margin`, holds it.
    let voxel_margin = Vector::splat(1.0e-2);

    let aabb1 = voxels1.local_aabb();
    // Loosen by `prediction` (like the other manifold generators do) so that speculative contacts
    // within the prediction distance are generated too.
    let aabb2_1 = parts2.local_aabb().transform_by(pos12).loosened(prediction);
    let domain2_1 = Aabb {
        mins: aabb2_1.mins - radius1 * 10.0,
        maxs: aabb2_1.maxs + radius1 * 10.0,
    };

    if let Some(intersection_aabb1) = aabb1.intersection(&aabb2_1) {
        for vox1 in voxels1.voxels_intersecting_local_aabb(&intersection_aabb1) {
            let vox_type1 = vox1.state.voxel_type();

            // TODO: would be nice to have a strategy to handle interior voxels for depenetration.
            if vox_type1 == VoxelType::Empty || vox_type1 == VoxelType::Interior {
                continue;
            }

            let canon1 = CanonicalVoxelShape::from_voxel(voxels1, &vox1);
            let (canonical_center1, canonical_shape1) = canon1.cuboid(voxels1, &vox1, domain2_1);
            let canonical_pose12 = Pose::from_translation(-canonical_center1) * pos12;

            // The parts close enough to this voxel to have a contact point on it: each one's contact
            // with the canonical shape is made once, and every voxel of that shape picks the points
            // that lie on it.
            let voxel_aabb1_2 = Cuboid::new(radius1 + voxel_margin)
                .compute_aabb(&(pos21 * Pose::from_translation(vox1.center)))
                .loosened(prediction);

            parts2.for_each_in_aabb(
                &voxel_aabb1_2,
                |leaf2, part_pos2, part_shape2, part_normals2| {
                    let key = [
                        canon1.workspace_key[0],
                        canon1.workspace_key[1],
                        leaf2 as u64,
                    ];

                    // TODO: could we refactor the workspace system between Voxels, HeightField, and CompoundShape?
                    //       (and maybe TriMesh too but it's using a different approach).
                    let (sub_detector, manifold_updated) =
                        match workspace.sub_detectors.entry(key.into()) {
                            Entry::Occupied(entry) => {
                                let sub_detector = entry.into_mut();

                                if sub_detector.timestamp != new_timestamp {
                                    let manifold = old_manifolds[sub_detector.manifold_id].take();
                                    *sub_detector = VoxelsShapeSubDetector {
                                        manifold_id: manifolds.len(),
                                        timestamp: new_timestamp,
                                        selected_contacts: 0,
                                    };

                                    manifolds.push(manifold);
                                    (sub_detector, false)
                                } else {
                                    (sub_detector, true)
                                }
                            }
                            Entry::Vacant(entry) => {
                                let sub_detector = VoxelsShapeSubDetector {
                                    manifold_id: manifolds.len(),
                                    selected_contacts: 0,
                                    timestamp: new_timestamp,
                                };

                                let vox_id = vox1.linear_id.flat_id() as u32;
                                let (id1, id2) = if flipped {
                                    (leaf2, vox_id)
                                } else {
                                    (vox_id, leaf2)
                                };
                                manifolds.push(ContactManifold::with_data(
                                    id1,
                                    id2,
                                    ManifoldData::default(),
                                ));

                                (entry.insert(sub_detector), false)
                            }
                        };

                    /*
                     * Update the contact manifold if needed.
                     */
                    let manifold = &mut manifolds[sub_detector.manifold_id];

                    let relative_pos12 = part_pos2.prepend_to(&canonical_pose12);

                    if !manifold_updated {
                        if deformable {
                            manifold.mark_shapes_deformed();
                        }

                        // If we already computed contacts in the previous simulation step, their
                        // local points are relative to the previously calculated canonical shape
                        // which might not have the same local center as the one computed in this
                        // step (because it’s based on the position of shape2 relative to voxels1).
                        // So we need to adjust the local points to account for the position difference
                        // and keep the point at the same "canonical-shape-space" location as in the previous frame.
                        let prev_center = if flipped {
                            manifold
                                .subshape_pos2()
                                .as_ref()
                                .map(|p| p.translation)
                                .unwrap_or_default()
                        } else {
                            manifold
                                .subshape_pos1()
                                .as_ref()
                                .map(|p| p.translation)
                                .unwrap_or_default()
                        };
                        let delta_center = canonical_center1 - prev_center;

                        if flipped {
                            for pt in &mut manifold.points {
                                pt.local_p2 -= delta_center;
                            }
                        } else {
                            for pt in &mut manifold.points {
                                pt.local_p1 -= delta_center;
                            }
                        }

                        // Update contacts.
                        if flipped {
                            manifold.set_subshape_pos1(part_pos2.copied());
                            manifold
                                .set_subshape_pos2(Some(Pose::from_translation(canonical_center1)));
                            let _ = dispatcher.contact_manifold_convex_convex(
                                &relative_pos12.inverse(),
                                part_shape2,
                                &canonical_shape1,
                                part_normals2,
                                None,
                                prediction,
                                manifold,
                            );
                        } else {
                            manifold
                                .set_subshape_pos1(Some(Pose::from_translation(canonical_center1)));
                            manifold.set_subshape_pos2(part_pos2.copied());
                            let _ = dispatcher.contact_manifold_convex_convex(
                                &relative_pos12,
                                &canonical_shape1,
                                part_shape2,
                                None,
                                part_normals2,
                                prediction,
                                manifold,
                            );
                        }
                    }

                    /*
                     * Filter-out points that don’t belong to this block.
                     */
                    let test_voxel = Cuboid::new(radius1 + voxel_margin);
                    let penetration_dir1 = if flipped {
                        manifold.local_n2
                    } else {
                        manifold.local_n1
                    };

                    for (i, pt) in manifold.points.iter().enumerate() {
                        if pt.dist < 0.0 {
                            // If this is a penetration, double-check that we are not hitting the
                            // interior of the infinitely expanded canonical shape by checking if
                            // the opposite normal had led to a better vector.
                            let cuboid1 = Cuboid::new(radius1);
                            let sp1 = cuboid1.local_support_point(-penetration_dir1) + vox1.center;
                            let sm2 = part_shape2
                                .as_support_map()
                                .expect("Unsupported collision pair.");
                            let sp2 = sm2.support_point(&relative_pos12, penetration_dir1)
                                + canonical_center1;
                            let test_dist = (sp2 - sp1).dot(-penetration_dir1);
                            let keep = test_dist < pt.dist;

                            if !keep {
                                // We don’t want to keep this point as it is an incorrect penetration
                                // caused by the canonical shape expansion.
                                continue;
                            }
                        }

                        let pt_in_voxel_space = if flipped {
                            manifold.subshape_pos2().transform_point(pt.local_p2) - vox1.center
                        } else {
                            manifold.subshape_pos1().transform_point(pt.local_p1) - vox1.center
                        };
                        sub_detector.selected_contacts |=
                            (test_voxel.contains_local_point(pt_in_voxel_space) as u32) << i;
                    }
                },
            );
        }
    }

    // Remove contacts marked as ignored.
    for sub_detector in workspace.sub_detectors.values() {
        if sub_detector.timestamp == new_timestamp {
            let manifold = &mut manifolds[sub_detector.manifold_id];
            let mut k = 0;
            manifold.points.retain(|_| {
                let keep = (sub_detector.selected_contacts & (1 << k)) != 0;
                k += 1;
                keep
            });
        }
    }

    // Remove detectors which no longer index a valid manifold.
    workspace
        .sub_detectors
        .retain(|_, detector| detector.timestamp == new_timestamp);
}
