use std::{fmt::Debug, path::Path, sync::Arc};

use glam::{Vec2, Vec3};
use rand::RngCore;

use crate::{
    aabb::Aabb,
    bvh::Bvh,
    hit::{HitRecord, Hittable},
    interval::Interval,
    material::{Bsdf, PrincipledBsdf},
    ray::Ray,
    texture::ImageTexture,
};

#[derive(Debug)]
pub struct Mesh {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    texcoords: Vec<Vec2>,
    triangles: Bvh<[u32; 3]>,
    material: Arc<dyn Bsdf>,
}

impl Mesh {
    fn new(mesh: tobj::Mesh, material: Arc<dyn Bsdf>) -> Self {
        let (positions, _) = mesh.positions.as_chunks::<3>();
        let (normals, _) = mesh.normals.as_chunks::<3>();
        let (texcoords, _) = mesh.texcoords.as_chunks::<2>();
        let (indices, _) = mesh.indices.as_chunks::<3>();

        let positions: Vec<_> = positions.iter().copied().map(Vec3::from).collect();
        let normals = normals.iter().copied().map(Vec3::from).collect();
        let texcoords = texcoords.iter().copied().map(Vec2::from).collect();
        let triangles = Bvh::new(indices.iter().copied(), |indices| {
            let [a, b, c] = indices.map(|i| positions[i as usize]);
            Aabb::from_corners(a.min(b).min(c), a.max(b).max(c))
        });

        Self {
            positions,
            normals,
            texcoords,
            triangles,
            material,
        }
    }

    // Möller-Trumbore. Only keep the distance and barycentric coordinates during traversal.
    #[inline]
    fn hit_triangle(&self, indices: [u32; 3], ray: Ray, ray_t: Interval) -> Option<(f32, Vec3)> {
        let [a, b, c] = indices.map(|i| self.positions[i as usize]);
        let ab = b - a;
        let ac = c - a;
        let p = ray.direction.cross(ac);
        let det = ab.dot(p);
        if det.abs() < 1e-8 {
            return None;
        }

        let inv_det = det.recip();
        let tvec = ray.origin - a;
        let u = tvec.dot(p) * inv_det;
        if u < 0.0 || u > 1.0 {
            return None;
        }

        let qvec = tvec.cross(ab);
        let v = ray.direction.dot(qvec) * inv_det;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }

        let t = ac.dot(qvec) * inv_det;
        ray_t
            .surrounds(t)
            .then_some((t, Vec3::new(1.0 - u - v, u, v)))
    }
}

impl Hittable for Mesh {
    fn hit(&self, ray: Ray, ray_t: Interval, _rng: &mut dyn RngCore) -> Option<HitRecord<'_>> {
        let (t, indices, weights) =
            self.triangles
                .closest_hit(ray, ray_t, |&indices, interval| {
                    self.hit_triangle(indices, ray, interval)
                })?;

        let [i, j, k] = indices.map(|i| i as usize);
        let [a, b, c] = [i, j, k].map(|i| self.positions[i]);
        let face = (b - a).cross(c - a).normalize();
        let uv = if self.texcoords.len() != self.positions.len() {
            Vec2::ZERO
        } else {
            weights.x * self.texcoords[i]
                + weights.y * self.texcoords[j]
                + weights.z * self.texcoords[k]
        };

        // Use winding for refraction and smooth normals for shading.
        let mut hit = HitRecord::new(ray, t, uv, face, self.material.as_ref());
        if self.normals.len() == self.positions.len() {
            let smooth = (weights.x * self.normals[i]
                + weights.y * self.normals[j]
                + weights.z * self.normals[k])
                .normalize_or_zero();
            let smooth = if hit.front_face { smooth } else { -smooth };
            if smooth.dot(hit.normal) > 0.0 && smooth.dot(ray.direction) < 0.0 {
                hit.normal = smooth;
            }
        }

        Some(hit)
    }

    fn bounding_box(&self) -> Aabb {
        self.triangles.bounds()
    }
}

pub fn load_obj_meshes(
    path: impl AsRef<Path> + Debug,
    default_material: Arc<dyn Bsdf>,
) -> anyhow::Result<Vec<Mesh>> {
    // Triangulate faces and give positions, normals and UVs a common index.
    let (models, materials) = tobj::load_obj(&path, &tobj::GPU_LOAD_OPTIONS)?;
    let materials = materials?;
    let mut loaded: Vec<Option<Arc<dyn Bsdf>>> = vec![None; materials.len()];
    let parent = path.as_ref().parent().unwrap_or(Path::new(""));
    let mut meshes = Vec::with_capacity(models.len());
    for model in models {
        let mesh = model.mesh;
        if mesh.indices.is_empty() {
            continue;
        }
        eprintln!(
            "Loading model \"{}\" with {} vertices and {} triangles...",
            model.name,
            mesh.positions.len() / 3,
            mesh.indices.len() / 3
        );

        // Different models can reference the same material and large image texture.
        let material = if let Some(id) = mesh.material_id {
            if let Some(material) = &loaded[id] {
                material.clone()
            } else {
                let mtl = &materials[id];
                let material: Arc<dyn Bsdf> = if let Some(texture) = &mtl.diffuse_texture {
                    let image = ImageTexture::load(parent.join(texture))?;
                    Arc::new(PrincipledBsdf::new(Arc::new(image)))
                } else if let Some([r, g, b]) = mtl.diffuse {
                    Arc::new(PrincipledBsdf::from_rgb(r, g, b))
                } else {
                    default_material.clone()
                };
                loaded[id] = Some(material.clone());
                material
            }
        } else {
            default_material.clone()
        };

        meshes.push(Mesh::new(mesh, material));
    }

    Ok(meshes)
}
