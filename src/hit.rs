use std::fmt::Debug;

use glam::{Vec2, Vec3};
use rand::RngCore;

use crate::{aabb::Aabb, interval::Interval, material::Bsdf, ray::Ray};

#[derive(Clone)]
pub struct HitRecord<'a> {
    pub point: Vec3,
    pub normal: Vec3,
    pub material: &'a dyn Bsdf,
    pub t: f32,
    pub uv: Vec2,
    pub front_face: bool,
}

impl<'a> HitRecord<'a> {
    #[inline]
    pub fn new(ray: Ray, t: f32, uv: Vec2, outward_normal: Vec3, material: &'a dyn Bsdf) -> Self {
        let front_face = ray.direction.dot(outward_normal) < 0.0;
        Self {
            point: ray.at(t),
            normal: if front_face {
                outward_normal
            } else {
                -outward_normal
            },
            material,
            t,
            uv,
            front_face,
        }
    }
}

pub trait Hittable: Send + Sync + Debug {
    fn hit(&self, ray: Ray, ray_t: Interval, rng: &mut dyn RngCore) -> Option<HitRecord<'_>>;

    fn bounding_box(&self) -> Aabb;

    fn pdf_value(&self, _origin: Vec3, _direction: Vec3, _rng: &mut dyn RngCore) -> f32 {
        0.0
    }

    fn random(&self, _origin: Vec3, _rng: &mut dyn RngCore) -> Vec3 {
        Vec3::X
    }
}
